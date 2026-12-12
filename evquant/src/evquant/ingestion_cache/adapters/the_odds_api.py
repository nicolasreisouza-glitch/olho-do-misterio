"""Adaptador The Odds API v4 (odds de várias casas por liga).

Factos confirmados na documentação oficial (the-odds-api.com/liveapi/guides/v4, lida a
2026-12-10 e de novo a 2026-12-11):

* Host ``https://api.the-odds-api.com``; ``GET /v4/sports/{sport}/odds/`` com ``regions``,
  ``markets`` (``h2h``, ``spreads``, ``totals``), ``oddsFormat=decimal``, ``dateFormat=iso``,
  ``bookmakers`` (prioridade sobre ``regions``; cada grupo de 10 casas conta como 1 região),
  ``commenceTimeFrom``/``commenceTimeTo`` em ISO 8601 (``2023-09-09T00:00:00Z``).
* Chave no cabeçalho ``x-api-key`` ("for extra privacy"): nunca vai no URL nem nos logs.
* Custo de ``/odds`` = mercados *pedidos* × regiões. Cabeçalhos ``x-requests-remaining``,
  ``x-requests-used``, ``x-requests-last``. 429 = ``EXCEEDED_FREQ_LIMIT``; quota mensal esgotada
  = ``OUT_OF_USAGE_CREDITS``. "If no events are returned, the request will not count against
  the usage quota".
* ``GET /v4/sports`` e ``GET /v4/sports/{sport}/events`` "do not count against the usage quota"
  e devolvem os mesmos cabeçalhos ``x-requests-*``: servem de sonda de quota e de calendário
  (``id``, ``sport_key``, ``commence_time``, ``home_team``, ``away_team``, sem odds) a custo 0.
* Plano gratuito "Starter": 500 créditos por mês, "Most bookmakers", sem odds históricas
  (página inicial, secção Get Access, lida a 2026-12-11).
* Casas (página bookmaker-apis, lida a 2026-12-11): nenhuma casa com licença portuguesa; a bet365
  só aparece como ``bet365_au`` (planos pagos, AFL/NRL). Para o mercado europeu: ``pinnacle``,
  ``betfair_ex_eu``, ``betclic_fr``, ``betano_uk``/``betano_de``, ``sport888``, ``williamhill``,
  ``betsson``, ``marathonbet``, ``onexbet``, ``unibet_*``, ``bwin_de``, entre outras.
* O ``last_update`` ao nível do mercado é "the last time our system saw odds for that market";
  o do bookmaker está obsoleto (usado só como recurso).
* Resposta: lista de eventos ``{id, sport_key, commence_time, home_team, away_team,
  bookmakers: [{key, title, last_update, markets: [{key, outcomes: [{name, price, point?}]}]}]}``.
  Em ``spreads`` cada resultado traz o nome da equipa e o seu ``point`` (handicap).
* Chaves de liga: ``soccer_epl``, ``soccer_spain_la_liga``, ``soccer_italy_serie_a``,
  ``soccer_germany_bundesliga``, ``soccer_france_ligue_one``, ``soccer_portugal_primeira_liga``,
  ``soccer_uefa_champs_league``, ``soccer_uefa_europa_league``,
  ``soccer_uefa_europa_conference_league`` (página sports-apis, lida a 2026-12-11).
  A Pinnacle é ``pinnacle`` (região ``eu``), com a nota "Odds are from public website which may
  incur a delay".

# TODO [VERIFY]: nome do resultado de empate no h2h de futebol (assumido "Draw"); impacto: sem
#   ele todos os 1X2 são recusados (fail-closed, nunca mal atribuídos). Fonte: uma resposta real.
# TODO [VERIFY]: nomes "Over"/"Under" nos ``totals`` de futebol; impacto: idem. Fonte: idem.
# TODO [VERIFY]: formato do corpo de erro e status HTTP de OUT_OF_USAGE_CREDITS; o adaptador
#   procura o código no corpo e usa ``x-requests-remaining = 0`` como sinal. Fonte: página
#   api-error-codes.html e uma resposta real.
# TODO [VERIFY]: dia e hora de reposição dos 500 créditos do plano gratuito (a página só diz que
#   os planos pagos renovam no dia do mês da subscrição); impacto: ritmo mensal do planeador.
#   O orquestrador reconcilia o consumo com a sonda gratuita ``/v4/sports`` em cada ciclo.
#   Fonte: painel dash.the-odds-api.com e cabeçalhos x-requests-* após a renovação.
"""

from __future__ import annotations

import json
import math
from datetime import datetime
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evquant.core_contracts.errors import ConfigurationError, SourcePayloadError
from evquant.core_contracts.schemas import (
    MarketKey,
    MarketKind,
    SourceFixtureRecord,
    SourceOddsRecord,
)
from evquant.core_contracts.timeutils import UtcDatetime, effective_ts, ensure_utc
from evquant.ingestion_cache.ports import (
    HttpRequest,
    HttpResponse,
    OddsQuery,
    ParseReport,
    QuotaObservation,
    RejectedRow,
    ResponseClass,
    ResponseKind,
)

SOURCE_ID: Final = "the_odds_api"
BASE_URL: Final = "https://api.the-odds-api.com"
API_KEY_HEADER: Final = "x-api-key"
MARKET_KEYS: Final[dict[MarketKind, str]] = {
    MarketKind.ONE_X_TWO: "h2h",
    MarketKind.OVER_UNDER: "totals",
    MarketKind.ASIAN_HANDICAP: "spreads",
}
KIND_BY_KEY: Final = {v: k for k, v in MARKET_KEYS.items()}
DRAW_NAME: Final = "Draw"
OVER_NAME: Final = "Over"
UNDER_NAME: Final = "Under"
BOOKMAKERS_PER_REGION: Final = 10
QUOTA_EXHAUSTED_CODE: Final = b"OUT_OF_USAGE_CREDITS"
SPORTS_PATH: Final = "/v4/sports/"
FREE_SUFFIXES: Final = ("/v4/sports/", "/events/")


class _Lenient(BaseModel):
    """Fronteira externa: campos novos da API são ignorados, os usados são validados."""

    model_config = ConfigDict(extra="ignore", frozen=True)


class _Outcome(_Lenient):
    name: str
    price: float
    point: float | None = None


class _Market(_Lenient):
    key: str
    last_update: UtcDatetime | None = None
    outcomes: list[_Outcome]


class _Bookmaker(_Lenient):
    key: str
    last_update: UtcDatetime | None = None
    markets: list[_Market]


class _Event(_Lenient):
    id: str
    sport_key: str
    commence_time: UtcDatetime
    home_team: str
    away_team: str
    bookmakers: list[_Bookmaker] = Field(default_factory=list)


def _iso_seconds(value: datetime) -> str:
    return ensure_utc(value).strftime("%Y-%m-%dT%H:%M:%SZ")


def _header_int(response: HttpResponse, name: str) -> int | None:
    raw = response.header(name)
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return int(value) if math.isfinite(value) and value >= 0 and value.is_integer() else None


class TheOddsApiAdapter:
    """``OddsSource`` + ``FixtureSource`` para a The Odds API v4."""

    def __init__(self, *, api_key: str) -> None:
        if not api_key.strip():
            raise ConfigurationError("api_key vazia")
        self._api_key = api_key

    def __repr__(self) -> str:
        return "TheOddsApiAdapter(api_key=***)"

    @property
    def source_id(self) -> str:
        return SOURCE_ID

    # ------------------------------------------------------------------ pedidos

    def _headers(self) -> tuple[tuple[str, str], ...]:
        return ((API_KEY_HEADER, self._api_key), ("Accept", "application/json"))

    @staticmethod
    def _sport(sport: str) -> str:
        if not sport or "/" in sport or sport != sport.strip():
            raise ConfigurationError(f"sport inválido: {sport!r}")
        return sport

    def build_sports_request(self) -> HttpRequest:
        """``GET /v4/sports/`` (custo 0): valida a chave e devolve o estado da quota."""
        return HttpRequest(
            url=f"{BASE_URL}{SPORTS_PATH}",
            headers=self._headers(),
            secret_headers=frozenset({API_KEY_HEADER}),
        )

    def build_events_request(self, sport: str) -> HttpRequest:
        """``GET /v4/sports/{sport}/events/`` (custo 0): calendário sem odds, datas ISO."""
        return HttpRequest(
            url=f"{BASE_URL}/v4/sports/{self._sport(sport)}/events/",
            params=(("dateFormat", "iso"),),
            headers=self._headers(),
            secret_headers=frozenset({API_KEY_HEADER}),
        )

    def build_odds_request(self, query: OddsQuery) -> HttpRequest:
        if len(query.competition_aliases) != 1:
            raise ConfigurationError("a The Odds API recebe uma liga (sport) por pedido")
        if not query.markets:
            raise ConfigurationError("pelo menos um mercado")
        markets = list(dict.fromkeys(MARKET_KEYS[m] for m in query.markets))
        params: list[tuple[str, str]] = [
            ("markets", ",".join(markets)),
            ("oddsFormat", "decimal"),
            ("dateFormat", "iso"),
        ]
        if query.book_aliases:
            params.append(("bookmakers", ",".join(query.book_aliases)))
        elif query.regions:
            params.append(("regions", ",".join(query.regions)))
        else:
            raise ConfigurationError("indica bookmakers ou regions")
        if query.commence_from_utc is not None:
            params.append(("commenceTimeFrom", _iso_seconds(query.commence_from_utc)))
        if query.commence_to_utc is not None:
            params.append(("commenceTimeTo", _iso_seconds(query.commence_to_utc)))
        sport = self._sport(query.competition_aliases[0])
        return HttpRequest(
            url=f"{BASE_URL}/v4/sports/{sport}/odds/",
            params=tuple(params),
            headers=self._headers(),
            secret_headers=frozenset({API_KEY_HEADER}),
        )

    def request_cost(self, request: HttpRequest) -> int:
        """``/sports`` e ``/events``: 0. ``/odds``: mercados × regiões (10 casas = 1 região).

        O custo é reservado antes do pedido; uma resposta sem eventos não conta na fonte e o
        livro de quotas corrige-se com os cabeçalhos ``x-requests-*``."""
        if request.url.endswith(FREE_SUFFIXES):
            return 0
        params = dict(request.params)
        markets = len([m for m in params.get("markets", "").split(",") if m])
        if "bookmakers" in params:
            books = len([b for b in params["bookmakers"].split(",") if b])
            regions = math.ceil(books / BOOKMAKERS_PER_REGION)
        else:
            regions = len([r for r in params.get("regions", "").split(",") if r])
        return max(1, markets * regions)

    # ------------------------------------------------------------------ respostas

    def classify(self, response: HttpResponse) -> ResponseClass:
        if response.status == 200:
            return ResponseClass(ResponseKind.OK)
        remaining = _header_int(response, "x-requests-remaining")
        if QUOTA_EXHAUSTED_CODE in response.body or remaining == 0:
            return ResponseClass(ResponseKind.QUOTA_EXHAUSTED, detail="OUT_OF_USAGE_CREDITS")
        if response.status == 429:
            return ResponseClass(ResponseKind.RATE_LIMITED, detail="EXCEEDED_FREQ_LIMIT")
        if 400 <= response.status < 500:
            return ResponseClass(ResponseKind.CLIENT_ERROR, detail=str(response.status))
        return ResponseClass(ResponseKind.SERVER_ERROR, detail=str(response.status))

    def quota_observation(self, response: HttpResponse) -> QuotaObservation | None:
        remaining = _header_int(response, "x-requests-remaining")
        used = _header_int(response, "x-requests-used")
        last = _header_int(response, "x-requests-last")
        if remaining is None and used is None and last is None:
            return None
        return QuotaObservation(remaining=remaining, used=used, last_cost=last)

    def _events(self, body: bytes) -> tuple[list[_Event], list[RejectedRow]]:
        try:
            payload = json.loads(body)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise SourcePayloadError(f"resposta não é JSON: {exc}") from None
        if not isinstance(payload, list):
            raise SourcePayloadError("esperada uma lista de eventos")
        events: list[_Event] = []
        rejected: list[RejectedRow] = []
        for index, item in enumerate(payload):
            try:
                events.append(_Event.model_validate(item))
            except ValidationError as exc:
                rejected.append(RejectedRow(f"evento #{index}", f"evento inválido: {exc}"))
        return events, rejected

    @staticmethod
    def _fixture(event: _Event) -> SourceFixtureRecord:
        return SourceFixtureRecord(
            source=SOURCE_ID,
            source_event_id=event.id,
            competition_alias=event.sport_key,
            home_alias=event.home_team,
            away_alias=event.away_team,
            kickoff_utc=event.commence_time,
        )

    def parse_fixtures(
        self, body: bytes, *, fetched_at_utc: datetime
    ) -> ParseReport[SourceFixtureRecord]:
        ensure_utc(fetched_at_utc, field="fetched_at_utc")
        events, rejected = self._events(body)
        fixtures: list[SourceFixtureRecord] = []
        for event in events:
            try:
                fixtures.append(self._fixture(event))
            except ValidationError as exc:
                rejected.append(RejectedRow(f"evento {event.id}", f"jogo inválido: {exc}"))
        return ParseReport(records=tuple(fixtures), rejected=tuple(rejected))

    def parse_odds(self, body: bytes, *, fetched_at_utc: datetime) -> ParseReport[SourceOddsRecord]:
        fetched = ensure_utc(fetched_at_utc, field="fetched_at_utc")
        events, rejected = self._events(body)
        records: list[SourceOddsRecord] = []
        skipped = 0
        for event in events:
            try:
                fixture = self._fixture(event)
            except ValidationError as exc:
                rejected.append(RejectedRow(f"evento {event.id}", f"jogo inválido: {exc}"))
                continue
            for book in event.bookmakers:
                for market in book.markets:
                    kind = KIND_BY_KEY.get(market.key)
                    if kind is None:
                        skipped += 1
                        continue
                    where = f"evento {event.id}/{book.key}/{market.key}"
                    try:
                        priced = _priced_lines(kind, market, event)
                    except ValueError as exc:
                        rejected.append(RejectedRow(where, str(exc)))
                        continue
                    stamp = effective_ts(fetched, market.last_update or book.last_update)
                    for line, prices in priced:
                        try:
                            records.append(
                                SourceOddsRecord(
                                    fixture=fixture,
                                    market=MarketKey(kind=kind, line=line),
                                    book_alias=book.key,
                                    odds=prices,
                                    source_ts_utc=market.last_update or book.last_update,
                                    fetched_at_utc=fetched,
                                    effective_ts_utc=stamp.effective_ts_utc,
                                    flags=tuple(stamp.flags),
                                )
                            )
                        except ValidationError as exc:
                            rejected.append(RejectedRow(where, f"odds inválidas: {exc}"))
        return ParseReport(records=tuple(records), rejected=tuple(rejected), skipped=skipped)


def _priced_lines(
    kind: MarketKind, market: _Market, event: _Event
) -> list[tuple[float | None, tuple[float, ...]]]:
    """Odds na ordem canónica por linha; levanta ``ValueError`` se o mercado for incoerente."""
    by_name: dict[str, list[_Outcome]] = {}
    for outcome in market.outcomes:
        by_name.setdefault(outcome.name, []).append(outcome)
    if kind is MarketKind.ONE_X_TWO:
        names = (event.home_team, DRAW_NAME, event.away_team)
        if sorted(by_name) != sorted(names) or any(len(by_name[n]) != 1 for n in names):
            raise ValueError(f"h2h sem exatamente casa/{DRAW_NAME}/fora: {sorted(by_name)}")
        return [(None, tuple(by_name[n][0].price for n in names))]
    if kind is MarketKind.OVER_UNDER:
        if set(by_name) != {OVER_NAME, UNDER_NAME}:
            raise ValueError(f"totals sem {OVER_NAME}/{UNDER_NAME}: {sorted(by_name)}")
        overs = {o.point: o.price for o in by_name[OVER_NAME]}
        unders = {o.point: o.price for o in by_name[UNDER_NAME]}
        if None in overs or None in unders or set(overs) != set(unders):
            raise ValueError("totals com linhas em falta ou desemparelhadas")
        if len(overs) != len(by_name[OVER_NAME]) or len(unders) != len(by_name[UNDER_NAME]):
            raise ValueError("totals com linhas repetidas")
        points = sorted(p for p in overs if p is not None)
        return [(p, (overs[p], unders[p])) for p in points]
    home = by_name.get(event.home_team, [])
    away = by_name.get(event.away_team, [])
    if len(home) != 1 or len(away) != 1 or len(by_name) != 2:
        raise ValueError(f"spreads sem exatamente um par casa/fora: {sorted(by_name)}")
    home_point, away_point = home[0].point, away[0].point
    if home_point is None or away_point is None or home_point != -away_point:
        raise ValueError(f"spreads com handicaps incoerentes: {home_point} / {away_point}")
    return [(home_point, (home[0].price, away[0].price))]
