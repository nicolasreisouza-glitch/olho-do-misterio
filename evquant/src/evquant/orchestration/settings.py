"""Configuração do orquestrador (YAML validado) e segredos (variáveis de ambiente / ``.env``).

As chaves de API nunca vivem no YAML nem no repositório: vêm de ``THE_ODDS_API_KEY`` e
``API_FOOTBALL_KEY`` (ambiente do processo ou ficheiro ``.env`` local, ignorado pelo git). O
ambiente do processo tem prioridade sobre o ficheiro.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Annotated, Final, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from evquant.core_contracts.errors import ConfigurationError
from evquant.ingestion_cache.adapters.api_football import SOURCE_ID as API_FOOTBALL
from evquant.ingestion_cache.adapters.football_data_csv import DIVISIONS
from evquant.ingestion_cache.adapters.football_data_csv import SOURCE_ID as FOOTBALL_DATA
from evquant.ingestion_cache.adapters.the_odds_api import BOOKMAKERS_PER_REGION
from evquant.ingestion_cache.adapters.the_odds_api import SOURCE_ID as THE_ODDS_API
from evquant.ingestion_cache.collection_plan import OddsBand, OddsPolicy
from evquant.ingestion_cache.config import IngestionSettings
from evquant.normalization_alignment.canonical_ids import CANONICAL_ID_PATTERN

ODDS_KEY_ENV: Final = "THE_ODDS_API_KEY"
API_FOOTBALL_KEY_ENV: Final = "API_FOOTBALL_KEY"
SEASON_FIRST_MONTH: Final = 7  # política: as épocas europeias arrancam em julho/agosto

CanonicalId = Annotated[str, StringConstraints(pattern=CANONICAL_ID_PATTERN)]
BookKey = Annotated[str, StringConstraints(pattern=r"^[a-z0-9_]+$")]
Positive = Annotated[timedelta, Field(gt=timedelta(0))]


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LeagueSettings(_Strict):
    """Uma competição e o seu identificador em cada fonte (``None`` = fonte não usada)."""

    competition_id: CanonicalId
    the_odds_api: Annotated[str, StringConstraints(pattern=r"^[a-z0-9_]+$")] | None = None
    football_data: str | None = None
    api_football: Annotated[int, Field(gt=0)] | None = None

    @model_validator(mode="after")
    def _check(self) -> LeagueSettings:
        if self.football_data is not None and self.football_data not in DIVISIONS:
            raise ValueError(f"football_data {self.football_data!r} fora de {DIVISIONS}")
        if self.the_odds_api is None and self.football_data is None and self.api_football is None:
            raise ValueError(f"{self.competition_id}: nenhuma fonte configurada")
        return self


class BandSettings(_Strict):
    name: Annotated[str, StringConstraints(min_length=1)]
    max_tau: Positive
    min_interval: Positive
    high_priority: bool = False


def _default_band_settings() -> tuple[BandSettings, ...]:
    return tuple(
        BandSettings(
            name=b.name,
            max_tau=b.max_tau,
            min_interval=b.min_interval,
            high_priority=b.high_priority,
        )
        for b in OddsPolicy().bands
    )


class OddsApiSettings(_Strict):
    """Casas e mercados pedidos à The Odds API e o ritmo dos snapshots.

    Custo de cada snapshot = ``len(markets) × ⌈casas/10⌉`` (casas = sharp + alvo)."""

    sharp_book: BookKey = "pinnacle"
    target_books: tuple[BookKey, ...] = (
        "betclic_fr",
        "betano_uk",
        "betfair_ex_eu",
        "sport888",
        "williamhill",
        "betsson",
        "marathonbet",
        "onexbet",
        "unibet_nl",
    )
    markets: tuple[Literal["h2h", "totals", "spreads"], ...] = ("h2h",)
    events_ttl: Positive = timedelta(hours=3)
    bands: tuple[BandSettings, ...] = Field(default_factory=_default_band_settings)
    burst_fraction: Annotated[float, Field(ge=0.0, le=1.0)] = 0.15
    reset_day: Annotated[int, Field(ge=1, le=28)] = 1
    max_per_cycle: Annotated[int, Field(ge=0)] | None = None

    @model_validator(mode="after")
    def _check(self) -> OddsApiSettings:
        books = (self.sharp_book, *self.target_books)
        if len(set(books)) != len(books):
            raise ValueError(f"casas repetidas (a sharp não pode ser alvo): {books}")
        if not self.markets or len(set(self.markets)) != len(self.markets):
            raise ValueError(f"mercados vazios ou repetidos: {self.markets}")
        self.policy()
        return self

    def books(self) -> tuple[str, ...]:
        return (self.sharp_book, *self.target_books)

    def snapshot_cost(self) -> int:
        regions = -(-len(self.books()) // BOOKMAKERS_PER_REGION)
        return len(self.markets) * regions

    def policy(self) -> OddsPolicy:
        bands = tuple(
            OddsBand(b.name, b.max_tau, b.min_interval, i, b.high_priority)
            for i, b in enumerate(self.bands)
        )
        try:
            return OddsPolicy(
                bands=bands, burst_fraction=self.burst_fraction, reset_day=self.reset_day
            )
        except ConfigurationError as exc:
            raise ValueError(str(exc)) from None


class FootballDataSettings(_Strict):
    """CSV gratuitos (resultados e odds Pinnacle passadas para o modelo)."""

    enabled: bool = True
    current_ttl: Positive = timedelta(hours=12)
    previous_ttl: Positive = timedelta(days=7)
    previous_seasons: Annotated[int, Field(ge=0, le=5)] = 1


class ApiFootballSettings(_Strict):
    """Jogos, ausências e onzes. Só corre com ``API_FOOTBALL_KEY``. No plano gratuito a época
    atual não está disponível (ver o adaptador): o primeiro pedido de jogos devolve erro e a
    liga fica em recuo ``blocked_backoff`` sem gastar mais pedidos."""

    enabled: bool = True
    season: Annotated[int, Field(ge=2000, le=2100)] | None = None
    fixtures_ttl: Positive = timedelta(hours=12)
    injuries_ttl: Positive = timedelta(hours=4)
    injuries_horizon: Positive = timedelta(hours=48)
    lineups_ttl: Positive = timedelta(minutes=15)
    lineup_window: Positive = timedelta(minutes=45)
    blocked_backoff: Positive = timedelta(hours=24)


class FeedSettings(_Strict):
    json_path: Path = Path("data/mesa-feed.json")
    csv_path: Path | None = Path("data/mesa-feed.csv")
    model: bool = True
    context: bool = True
    max_staleness: Positive = timedelta(hours=12)
    refresh_every: Positive = timedelta(minutes=30)
    provisional_teams: bool = True
    venues_path: Path | None = None


class OrchestratorSettings(_Strict):
    database: Path = Path("data/evquant.sqlite")
    aliases: Path = Path("config/aliases.example.yaml")
    cycle_interval: Positive = timedelta(minutes=15)
    leagues: tuple[LeagueSettings, ...]
    the_odds_api: OddsApiSettings = OddsApiSettings()
    football_data: FootballDataSettings = FootballDataSettings()
    api_football: ApiFootballSettings = ApiFootballSettings()
    feed: FeedSettings = FeedSettings()
    ingestion: IngestionSettings

    @model_validator(mode="after")
    def _check(self) -> OrchestratorSettings:
        ids = [league.competition_id for league in self.leagues]
        if not ids or len(set(ids)) != len(ids):
            raise ValueError(f"competições vazias ou repetidas: {ids}")
        for attr in ("the_odds_api", "football_data", "api_football"):
            values = [getattr(lg, attr) for lg in self.leagues if getattr(lg, attr) is not None]
            if len(set(values)) != len(values):
                raise ValueError(f"{attr}: identificadores repetidos {values}")
        configured = {s.source_id for s in self.ingestion.sources}
        needed = set()
        if any(lg.the_odds_api for lg in self.leagues):
            needed.add(THE_ODDS_API)
        if self.football_data.enabled and any(lg.football_data for lg in self.leagues):
            needed.add(FOOTBALL_DATA)
        if self.api_football.enabled and any(lg.api_football for lg in self.leagues):
            needed.add(API_FOOTBALL)
        missing = sorted(needed - configured)
        if missing:
            raise ValueError(f"fontes sem bucket/quota/breaker em 'ingestion': {missing}")
        return self


def load_orchestrator_settings(data: Mapping[str, object]) -> OrchestratorSettings:
    return OrchestratorSettings.model_validate(data)


def load_orchestrator_settings_yaml(text: str) -> OrchestratorSettings:
    data = yaml.safe_load(text)
    if not isinstance(data, dict):
        raise ConfigurationError("o YAML do orquestrador tem de ser um mapeamento na raiz")
    return load_orchestrator_settings(data)


def season_start_year(day: date) -> int:
    """Ano de início da época em curso (``2026-12-11`` → 2026; ``2027-03-01`` → 2026)."""
    return day.year if day.month >= SEASON_FIRST_MONTH else day.year - 1


# --------------------------------------------------------------------------- segredos

_ENV_LINE: Final = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*)$")


def parse_env_file(text: str) -> dict[str, str]:
    """``KEY=VALUE`` por linha (``#`` comenta, ``export`` opcional, aspas simples/duplas
    retiradas). Linhas que não sejam atribuições levantam: um ``.env`` mal escrito não é
    ignorado em silêncio."""
    out: dict[str, str] = {}
    for number, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        match = _ENV_LINE.match(line)
        if match is None:
            raise ConfigurationError(f".env linha {number}: esperado NOME=valor")
        name, value = match.group(1), match.group(2).strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        out[name] = value
    return out


def _key(environ: Mapping[str, str], name: str) -> str | None:
    value = environ.get(name, "").strip()
    if not value:
        return None
    if any(ch.isspace() for ch in value) or "'" in value or '"' in value:
        raise ConfigurationError(f"{name} tem espaços ou aspas: copia só a chave")
    return value


@dataclass(frozen=True, slots=True)
class Secrets:
    the_odds_api_key: str | None
    api_football_key: str | None

    @classmethod
    def from_environ(cls, environ: Mapping[str, str]) -> Secrets:
        return cls(
            the_odds_api_key=_key(environ, ODDS_KEY_ENV),
            api_football_key=_key(environ, API_FOOTBALL_KEY_ENV),
        )

    def __repr__(self) -> str:
        def mark(value: str | None) -> str:
            return "None" if value is None else "***"

        return (
            f"Secrets(the_odds_api_key={mark(self.the_odds_api_key)}, "
            f"api_football_key={mark(self.api_football_key)})"
        )

    __str__ = __repr__


def merged_environ(process: Mapping[str, str], env_file_text: str | None) -> dict[str, str]:
    """Ambiente efetivo: ficheiro ``.env`` por baixo, ambiente do processo por cima."""
    merged = {} if env_file_text is None else parse_env_file(env_file_text)
    merged.update(process)
    return merged
