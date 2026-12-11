"""Adaptador OddsPapi v4 (planos self-serve), odds por liga de uma casa.

Factos confirmados na documentação oficial (oddspapi-v4.mintlify.site, lida a 2026-12-10):

* Base ``https://api.oddspapi.io/v4``; chave no parâmetro ``apiKey`` (tratado como segredo:
  nunca entra no ``request_key`` nem em logs).
* ``GET /v4/odds-by-tournaments?tournamentIds=<até 5, separados por vírgula>&bookmaker=<uma
  casa>``. Limite: ≥ 1 s entre chamadas por chave; 1 pedido de quota por chamada. Nos planos
  self-serve a Pinnacle é ``pinnacle+30``.
* Por jogo: ``fixtureId``, ``participant1Id`` (equipa da casa), ``participant2Id``, ``sportId``
  (futebol = 10), ``tournamentId``, ``statusId`` (0 = por começar), ``startTime`` (UTC),
  ``bookmakerOdds{slug: {bookmakerIsActive, suspended, markets{marketId: {marketActive,
  outcomes{outcomeId: {players{"0": {active, price, changedAt, …}}}}}}}}``.
* Mercado ``101`` = futebol "Full Time Result" (``1x2``, ``fulltime``) com resultados
  ``101``/``102``/``103`` = ``1``/``X``/``2``. O catálogo ``GET /v4/markets`` devolve
  ``{marketId, marketName, marketType, period, handicap, playerProp, outcomes[{outcomeId,
  outcomeName}]}``; ``handicap`` é a linha (``0`` sem linha).
* ``active: false`` → o preço não deve ser usado; ``bookmakerIsActive: false`` → a casa não
  pode ser atualizada e o preço pode estar desatualizado (``PROVIDER_STALE``).
* Quota mensal (gratuita: reinicia às 00:00 UTC do dia 1); ``/v4/historical-odds`` não conta;
  ``/v4/account`` não conta e expõe ``subscriptions[].request_limit``/``request_count``.
  429 com ``error.code`` ``RATE_LIMITED`` (+ ``retryMs``; a chamada CONTA na quota) ou
  ``REQUEST_LIMIT_EXCEEDED`` (quota esgotada).

Segurança: a resposta de ``/v4/account`` contém ``api_key``. Nunca a passar pelo ``Fetcher``
(que guarda bytes brutos): enviar com o transporte e interpretar com :meth:`parse_account`.

# TODO [VERIFY]: a página do endpoint mostra um único objeto, o quickstart itera uma lista;
#   aceitam-se as duas formas. Impacto: nenhum (ambas tratadas). Fonte: uma resposta real.
# TODO [VERIFY]: nomes ``Over``/``Under`` dos ``totals`` no catálogo (a tabela mostra
#   "Over / Under"); impacto: totais ignorados se diferirem. Fonte: GET /v4/markets.
# TODO [VERIFY]: convenção de sinal da linha nos ``spreads`` (resultados "1 / 2"); até lá os
#   spreads NÃO são interpretados (ignorados, nunca mal atribuídos). Fonte: GET /v4/markets.
# TODO [VERIFY]: filtros opcionais de ``GET /v4/markets`` (ex.: por desporto) não confirmados;
#   o pedido vai sem filtros. Fonte: página get-markets da documentação.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Final

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from evquant.core_contracts.errors import ConfigurationError, SourcePayloadError
from evquant.core_contracts.quality import QualityFlag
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

SOURCE_ID: Final = "oddspapi"
BASE_URL: Final = "https://api.oddspapi.io/v4"
API_KEY_PARAM: Final = "apiKey"
MAX_TOURNAMENTS: Final = 5
SOCCER_SPORT_ID: Final = 10
NOT_STARTED_STATUS: Final = 0
REGULAR_PLAYER: Final = "0"
UNMETERED_PATHS: Final = ("/v4/account", "/v4/historical-odds")
_OUTCOME_NAMES: Final[dict[str, tuple[MarketKind, tuple[str, ...]]]] = {
    "1x2": (MarketKind.ONE_X_TWO, ("1", "X", "2")),
    "totals": (MarketKind.OVER_UNDER, ("Over", "Under")),
}


@dataclass(frozen=True, slots=True)
class MarketSpec:
    """Mercado do catálogo que o sistema sabe interpretar, com os resultados na ordem canónica."""

    market_id: str
    kind: MarketKind
    line: float | None
    outcome_ids: tuple[str, ...]

    def key(self) -> MarketKey:
        return MarketKey(kind=self.kind, line=self.line)


# Único mercado confirmado literalmente na documentação; o resto vem de GET /v4/markets.
DEFAULT_CATALOG: Final[Mapping[str, MarketSpec]] = {
    "101": MarketSpec("101", MarketKind.ONE_X_TWO, None, ("101", "102", "103")),
}


class _Lenient(BaseModel):
    """Fronteira externa: campos desconhecidos ignorados, os usados validados."""

    model_config = ConfigDict(extra="ignore", frozen=True)


class _CatalogOutcome(_Lenient):
    outcome_id: int | str = Field(alias="outcomeId")
    outcome_name: str = Field(alias="outcomeName")


class _CatalogMarket(_Lenient):
    market_id: int | str = Field(alias="marketId")
    market_type: str = Field(alias="marketType")
    period: str
    handicap: float
    player_prop: bool = Field(alias="playerProp")
    outcomes: list[_CatalogOutcome]


class _Player(_Lenient):
    active: bool
    price: float | None = None
    changed_at: UtcDatetime | None = Field(default=None, alias="changedAt")


class _Outcome(_Lenient):
    players: dict[str, _Player]


class _Market(_Lenient):
    market_active: bool = Field(alias="marketActive")
    outcomes: dict[str, _Outcome]


class _Book(_Lenient):
    bookmaker_is_active: bool = Field(alias="bookmakerIsActive")
    suspended: bool
    markets: dict[str, _Market] = Field(default_factory=dict)


class _Fixture(_Lenient):
    fixture_id: str = Field(alias="fixtureId")
    participant1_id: int = Field(alias="participant1Id")
    participant2_id: int = Field(alias="participant2Id")
    sport_id: int = Field(alias="sportId")
    tournament_id: int = Field(alias="tournamentId")
    status_id: int = Field(alias="statusId")
    start_time: UtcDatetime = Field(alias="startTime")
    bookmaker_odds: dict[str, _Book] = Field(default_factory=dict, alias="bookmakerOdds")


class _Subscription(_Lenient):
    subscription_id: str
    is_active: bool
    request_limit: int | None = None
    request_count: int | None = None


class _Account(_Lenient):
    current_subscription_id: str | None = None
    subscriptions: list[_Subscription]


class _ErrorBody(_Lenient):
    code: str | None = None
    retry_ms: float | None = Field(default=None, alias="retryMs")


class _ErrorEnvelope(_Lenient):
    error: _ErrorBody


def _json(body: bytes) -> object:
    try:
        return json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SourcePayloadError(f"resposta não é JSON: {exc}") from None


def parse_market_catalog(body: bytes) -> dict[str, MarketSpec]:
    """Catálogo ``GET /v4/markets`` → mercados interpretáveis (1x2 e totais, tempo regulamentar).

    Mercados de jogador, outros períodos e tipos (incl. ``spreads``) são omitidos.
    Levanta ``SourcePayloadError`` se o catálogo for ilegível.
    """
    payload = _json(body)
    if not isinstance(payload, list):
        raise SourcePayloadError("catálogo de mercados: esperada uma lista")
    catalog: dict[str, MarketSpec] = {}
    for index, item in enumerate(payload):
        try:
            market = _CatalogMarket.model_validate(item)
        except ValidationError as exc:
            raise SourcePayloadError(f"catálogo: mercado #{index} inválido: {exc}") from None
        wanted = _OUTCOME_NAMES.get(market.market_type)
        if wanted is None or market.period != "fulltime" or market.player_prop:
            continue
        kind, names = wanted
        by_name = {o.outcome_name: str(o.outcome_id) for o in market.outcomes}
        if len(by_name) != len(market.outcomes) or set(by_name) != set(names):
            continue
        line = None if kind is MarketKind.ONE_X_TWO else market.handicap
        if kind is MarketKind.ONE_X_TWO and market.handicap != 0:
            continue
        spec = MarketSpec(str(market.market_id), kind, line, tuple(by_name[n] for n in names))
        try:
            spec.key()
        except ValidationError:
            continue
        catalog[spec.market_id] = spec
    return catalog


class OddsPapiAdapter:
    """``OddsSource`` + ``FixtureSource`` para ``/v4/odds-by-tournaments``."""

    def __init__(self, *, api_key: str, catalog: Mapping[str, MarketSpec] | None = None) -> None:
        if not api_key.strip():
            raise ConfigurationError("api_key vazia")
        self._api_key = api_key
        self._catalog = dict(DEFAULT_CATALOG if catalog is None else catalog)
        for market_id, spec in self._catalog.items():
            if market_id != spec.market_id:
                raise ConfigurationError(f"catálogo incoerente: {market_id} != {spec.market_id}")

    def __repr__(self) -> str:
        return f"OddsPapiAdapter(api_key=***, markets={sorted(self._catalog)})"

    @property
    def source_id(self) -> str:
        return SOURCE_ID

    # ------------------------------------------------------------------ pedidos

    def _request(self, path: str, params: tuple[tuple[str, str], ...] = ()) -> HttpRequest:
        return HttpRequest(
            url=f"{BASE_URL}{path}",
            params=(*params, (API_KEY_PARAM, self._api_key)),
            headers=(("Accept", "application/json"),),
            secret_params=frozenset({API_KEY_PARAM}),
        )

    def build_odds_request(self, query: OddsQuery) -> HttpRequest:
        ids = query.competition_aliases
        if not 1 <= len(ids) <= MAX_TOURNAMENTS:
            raise ConfigurationError(f"1 a {MAX_TOURNAMENTS} tournamentIds, recebidos {len(ids)}")
        if any(not t.isdigit() for t in ids) or len(set(ids)) != len(ids):
            raise ConfigurationError(f"tournamentIds têm de ser inteiros distintos: {ids}")
        if len(query.book_aliases) != 1:
            raise ConfigurationError("odds-by-tournaments exige exatamente uma casa (bookmaker)")
        if query.regions or query.commence_from_utc or query.commence_to_utc:
            raise ConfigurationError("odds-by-tournaments não aceita regiões nem filtros de data")
        return self._request(
            "/odds-by-tournaments",
            (("tournamentIds", ",".join(ids)), ("bookmaker", query.book_aliases[0])),
        )

    def build_markets_request(self) -> HttpRequest:
        """Catálogo de mercados (conta 1 pedido; guardar em cache)."""
        return self._request("/markets")

    def build_account_request(self) -> HttpRequest:
        """Estado da subscrição (não conta na quota). A resposta contém a chave: não persistir."""
        return self._request("/account")

    def request_cost(self, request: HttpRequest) -> int:
        """1 pedido por chamada faturável; 0 em ``/v4/account`` e ``/v4/historical-odds``."""
        return 0 if request.url.endswith(UNMETERED_PATHS) else 1

    # ------------------------------------------------------------------ respostas

    def classify(self, response: HttpResponse) -> ResponseClass:
        if response.status == 200:
            return ResponseClass(ResponseKind.OK)
        error: _ErrorBody | None
        try:
            error = _ErrorEnvelope.model_validate_json(response.body).error
        except ValidationError:
            error = None
        code = error.code if error is not None else None
        if code == "REQUEST_LIMIT_EXCEEDED":
            return ResponseClass(ResponseKind.QUOTA_EXHAUSTED, detail=code)
        if code == "RATE_LIMITED" or response.status == 429:
            retry = error.retry_ms if error is not None else None
            retry_s = retry / 1000.0 if retry is not None and math.isfinite(retry) else None
            return ResponseClass(
                ResponseKind.RATE_LIMITED,
                retry_after_s=max(0.0, retry_s) if retry_s is not None else None,
                detail=code or "429",
            )
        kind = ResponseKind.CLIENT_ERROR if response.status < 500 else ResponseKind.SERVER_ERROR
        return ResponseClass(kind, detail=code or str(response.status))

    def quota_observation(self, response: HttpResponse) -> QuotaObservation | None:
        """A OddsPapi não documenta cabeçalhos de quota: usar :meth:`parse_account`."""
        return None

    def parse_account(self, body: bytes) -> QuotaObservation:
        """Quota da subscrição atual (``request_limit``/``request_count``)."""
        try:
            account = _Account.model_validate_json(body)
        except ValidationError as exc:
            raise SourcePayloadError(f"conta inválida: {exc.error_count()} erro(s)") from None
        active = [s for s in account.subscriptions if s.is_active]
        current = [s for s in active if s.subscription_id == account.current_subscription_id]
        chosen = current or active
        if len(chosen) != 1:
            raise SourcePayloadError(f"esperada 1 subscrição ativa, encontradas {len(chosen)}")
        sub = chosen[0]
        remaining = None
        if sub.request_limit is not None and sub.request_count is not None:
            remaining = max(0, sub.request_limit - sub.request_count)
        return QuotaObservation(
            remaining=remaining, used=sub.request_count, limit=sub.request_limit
        )

    def _fixtures(self, body: bytes) -> tuple[list[_Fixture], list[RejectedRow], int]:
        payload = _json(body)
        items = payload if isinstance(payload, list) else [payload]
        fixtures: list[_Fixture] = []
        rejected: list[RejectedRow] = []
        skipped = 0
        for index, item in enumerate(items):
            try:
                fixture = _Fixture.model_validate(item)
            except ValidationError as exc:
                rejected.append(RejectedRow(f"fixture #{index}", f"jogo inválido: {exc}"))
                continue
            if fixture.sport_id != SOCCER_SPORT_ID or fixture.status_id != NOT_STARTED_STATUS:
                skipped += 1
                continue
            fixtures.append(fixture)
        return fixtures, rejected, skipped

    @staticmethod
    def _fixture_record(fixture: _Fixture) -> SourceFixtureRecord:
        return SourceFixtureRecord(
            source=SOURCE_ID,
            source_event_id=fixture.fixture_id,
            competition_alias=str(fixture.tournament_id),
            home_alias=str(fixture.participant1_id),
            away_alias=str(fixture.participant2_id),
            kickoff_utc=fixture.start_time,
        )

    def parse_fixtures(
        self, body: bytes, *, fetched_at_utc: datetime
    ) -> ParseReport[SourceFixtureRecord]:
        ensure_utc(fetched_at_utc, field="fetched_at_utc")
        fixtures, rejected, skipped = self._fixtures(body)
        records: list[SourceFixtureRecord] = []
        for fixture in fixtures:
            try:
                records.append(self._fixture_record(fixture))
            except ValidationError as exc:
                rejected.append(RejectedRow(f"fixture {fixture.fixture_id}", str(exc)))
        return ParseReport(tuple(records), tuple(rejected), skipped)

    def parse_odds(self, body: bytes, *, fetched_at_utc: datetime) -> ParseReport[SourceOddsRecord]:
        fetched = ensure_utc(fetched_at_utc, field="fetched_at_utc")
        fixtures, rejected, skipped = self._fixtures(body)
        records: list[SourceOddsRecord] = []
        for fixture in fixtures:
            try:
                source_fixture = self._fixture_record(fixture)
            except ValidationError as exc:
                rejected.append(RejectedRow(f"fixture {fixture.fixture_id}", str(exc)))
                continue
            for slug, book in sorted(fixture.bookmaker_odds.items()):
                if book.suspended:
                    skipped += len(book.markets)
                    continue
                stale = () if book.bookmaker_is_active else (QualityFlag.PROVIDER_STALE,)
                for market_id, market in sorted(book.markets.items()):
                    spec = self._catalog.get(market_id)
                    if spec is None or not market.market_active:
                        skipped += 1
                        continue
                    where = f"fixture {fixture.fixture_id}/{slug}/{market_id}"
                    priced = _prices(spec, market)
                    if isinstance(priced, str):
                        if priced:
                            rejected.append(RejectedRow(where, priced))
                        else:
                            skipped += 1
                        continue
                    odds, source_ts = priced
                    stamp = effective_ts(fetched, source_ts)
                    try:
                        records.append(
                            SourceOddsRecord(
                                fixture=source_fixture,
                                market=spec.key(),
                                book_alias=slug,
                                odds=odds,
                                source_ts_utc=source_ts,
                                fetched_at_utc=fetched,
                                effective_ts_utc=stamp.effective_ts_utc,
                                flags=(*stamp.flags, *stale),
                            )
                        )
                    except ValidationError as exc:
                        rejected.append(RejectedRow(where, f"odds inválidas: {exc}"))
        return ParseReport(tuple(records), tuple(rejected), skipped)


def _prices(spec: MarketSpec, market: _Market) -> tuple[tuple[float, ...], datetime | None] | str:
    """Odds na ordem canónica e o ``changedAt`` mais recente.

    Devolve ``""`` se algum preço estiver inativo (ignorar: a fonte diz para não usar) ou a
    descrição do problema se o mercado estiver incompleto.
    """
    odds: list[float] = []
    stamps: list[datetime] = []
    for outcome_id in spec.outcome_ids:
        outcome = market.outcomes.get(outcome_id)
        player = outcome.players.get(REGULAR_PLAYER) if outcome is not None else None
        if player is None:
            return f"resultado {outcome_id} em falta"
        if not player.active:
            return ""
        if player.price is None:
            return f"resultado {outcome_id} sem preço"
        odds.append(player.price)
        if player.changed_at is not None:
            stamps.append(player.changed_at)
    return tuple(odds), (max(stamps) if stamps else None)
