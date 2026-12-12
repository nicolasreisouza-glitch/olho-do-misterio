"""Adaptadores e identidades dos pedidos do orquestrador (partilhados pela recolha e pela leitura).

A identidade de um pedido (``request_key``) não inclui segredos: para reler o cache sem chave
(ex.: gerar o feed numa máquina sem ``.env``), os adaptadores são construídos com
:data:`OFFLINE_KEY`, uma chave fictícia que nunca é enviada (nenhum pedido sai sem chave real:
``Sources.odds_live``/``api_football_live`` são falsos).
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Final

from evquant.core_contracts.schemas import MarketKind
from evquant.ingestion_cache.adapters.api_football import BASE_URL as API_FOOTBALL_URL
from evquant.ingestion_cache.adapters.api_football import ApiFootballAdapter
from evquant.ingestion_cache.adapters.football_data_csv import FootballDataCsvAdapter
from evquant.ingestion_cache.adapters.the_odds_api import BASE_URL as ODDS_URL
from evquant.ingestion_cache.adapters.the_odds_api import TheOddsApiAdapter
from evquant.ingestion_cache.ports import HttpRequest, OddsQuery
from evquant.orchestration.settings import (
    LeagueSettings,
    OrchestratorSettings,
    Secrets,
    season_start_year,
)

OFFLINE_KEY: Final = "offline-cache-read"
MARKETS: Final = {
    "h2h": MarketKind.ONE_X_TWO,
    "totals": MarketKind.OVER_UNDER,
    "spreads": MarketKind.ASIAN_HANDICAP,
}
FD_BOOKS: Final = ("pinnacle",)  # só a referência sharp passada (desempenho OOS do modelo)


@dataclass(frozen=True, slots=True)
class Sources:
    odds: TheOddsApiAdapter
    odds_live: bool
    api_football: ApiFootballAdapter
    api_football_live: bool
    football_data: FootballDataCsvAdapter


def build_sources(settings: OrchestratorSettings, secrets: Secrets) -> Sources:
    odds_key = secrets.the_odds_api_key
    apif_key = secrets.api_football_key
    uses_odds = any(lg.the_odds_api for lg in settings.leagues)
    uses_apif = settings.api_football.enabled and any(lg.api_football for lg in settings.leagues)
    return Sources(
        odds=TheOddsApiAdapter(api_key=odds_key or OFFLINE_KEY),
        odds_live=uses_odds and odds_key is not None,
        api_football=ApiFootballAdapter(api_key=apif_key or OFFLINE_KEY),
        api_football_live=uses_apif and apif_key is not None,
        football_data=FootballDataCsvAdapter(books=FD_BOOKS),
    )


def odds_request(sources: Sources, settings: OrchestratorSettings, sport: str) -> HttpRequest:
    cfg = settings.the_odds_api
    return sources.odds.build_odds_request(
        OddsQuery(
            competition_aliases=(sport,),
            markets=tuple(MARKETS[m] for m in cfg.markets),
            book_aliases=cfg.books(),
        )
    )


def odds_url_prefix(sport: str) -> str:
    """Prefixo de todas as variantes de ``/odds`` de uma liga (casas/mercados mudam)."""
    return f"{ODDS_URL}/v4/sports/{sport}/odds/"


def events_request(sources: Sources, sport: str) -> HttpRequest:
    return sources.odds.build_events_request(sport)


def api_football_season(settings: OrchestratorSettings, today: date) -> int:
    return settings.api_football.season or season_start_year(today)


def apif_fixtures_request(sources: Sources, league: LeagueSettings, season: int) -> HttpRequest:
    if league.api_football is None:
        raise ValueError(f"{league.competition_id}: sem id da API-Football")
    return sources.api_football.build_fixtures_request(league_id=league.api_football, season=season)


def apif_url(path: str) -> str:
    return f"{API_FOOTBALL_URL}/{path}"


def fd_seasons(settings: OrchestratorSettings, today: date) -> tuple[int, ...]:
    """Época atual primeiro, depois as anteriores pedidas."""
    current = season_start_year(today)
    return tuple(current - i for i in range(settings.football_data.previous_seasons + 1))


def fd_request(sources: Sources, league: LeagueSettings, season: int) -> HttpRequest:
    if league.football_data is None:
        raise ValueError(f"{league.competition_id}: sem divisão do Football-Data")
    return sources.football_data.build_history_request(league.football_data, season)
