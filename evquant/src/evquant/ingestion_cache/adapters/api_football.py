"""Adaptador API-Football v3 (jogos, resultados, estatísticas e ausências).

Factos confirmados na documentação oficial "API-FOOTBALL (3.9.3)"
(api-sports.io/documentation/football/v3, lida a 2026-12-11):

* Base ``https://v3.football.api-sports.io/``; só pedidos ``GET``; só o cabeçalho
  ``x-apisports-key`` é aceite (outros cabeçalhos dão erro): a chave nunca vai no URL.
* Cabeçalhos de resposta: ``x-ratelimit-requests-limit`` / ``x-ratelimit-requests-remaining``
  (pedidos por dia da subscrição) e ``X-RateLimit-Limit`` / ``X-RateLimit-Remaining`` (por
  minuto). Exceder o ritmo por minuto pode levar a bloqueio pela firewall "sem aviso prévio".
* ``/status`` "não conta para a quota diária" (logo os restantes pedidos contam).
* Envelope: ``{get, parameters, errors, results, paging: {current, total}, response}``.
  Respostas documentadas: 200, 204 (sem conteúdo), 499 (Time Out), 500.
* ``GET /fixtures``: ``id``, ``ids`` (máx. 20, ``"id-id-id"``), ``live``, ``date``
  (``YYYY-MM-DD``), ``league``, ``season`` (``YYYY``), ``team``, ``last``, ``next``, ``from``,
  ``to``, ``round``, ``status``, ``venue``, ``timezone``. Item: ``fixture{id, timezone, date
  (ISO com fuso), timestamp, status{long, short, elapsed, extra}}``, ``league{id, name, country,
  season, round}``, ``teams{home{id, name, winner}, away{…}}``, ``goals{home, away}``,
  ``score{halftime, fulltime, extratime, penalty}``. Estados: ``TBD NS 1H HT 2H ET BT P SUSP INT
  FT AET PEN PST CANC ABD AWD WO LIVE``; ``FT`` = "Finished in the regular time".
* ``GET /fixtures/statistics``: ``fixture`` (obrigatório), ``team``, ``type``, ``half``. Tipos
  documentados: Shots on Goal, Shots off Goal, Shots insidebox, Shots outsidebox, Total Shots,
  Blocked Shots, Fouls, Corner Kicks, Offsides, Ball Possession (``"32%"``), Yellow Cards, Red
  Cards, Goalkeeper Saves, Total passes, Passes accurate, Passes %. **Nenhum xG documentado.**
* ``GET /injuries``: ``league``, ``season`` (obrigatório com league/team/player), ``fixture``,
  ``team``, ``player``, ``date``, ``ids`` (máx. 20), ``timezone``. Item: ``player{id, name,
  type ("Missing Fixture" | "Questionable"), reason}``, ``team{id, name}``, ``fixture{id,
  timezone, date, timestamp}``, ``league{…}``. Dados desde abril de 2021, atualizados a cada 4 h.
  ``Missing Fixture`` = "The player will not play the fixture" (→ ``OUT``); ``Questionable`` = "the
  player may eventually play the fixture" (→ ``DOUBTFUL``).
* ``GET /fixtures/lineups``: ``fixture`` (obrigatório), ``team``, ``player``, ``type``. Item:
  ``team{id, name, logo, colors}``, ``formation``, ``startXI[{player{id, name, number, pos,
  grid}}]``, ``substitutes[…]``, ``coach{…}``. "Lineups are available between 20 and 40 minutes
  before the fixture when the competition covers this feature" (cobertura em ``/leagues``);
  atualizado a cada 15 minutos.
* ``GET /fixtures/players``: ``fixture`` (obrigatório), ``team``. Item: ``team{id, name, logo,
  update}``, ``players[{player{id, name, photo}, statistics[{games{minutes, number, position,
  rating, captain, substitute}, shots{total, on}, goals{…}, passes{total, key, accuracy}, …}]}]``.
  O exemplo oficial tem campos ``null`` (``goals.total``, ``tackles.total``).
* ``/fixtures`` e ``/injuries`` não documentam o parâmetro ``page``.

Plano gratuito (confirmado a 2026-12-11):

* www.api-football.com/pricing: "Free — $0 — 100 Requests / day", todos os endpoints, "Free
  plans are limited in terms of available seasons"; ao esgotar a quota "the API automatically
  stops processing requests and sends an error message".
* Guia oficial "How to get all data from a league with API-FOOTBALL": "Free access covers seasons
  from ``Year-4`` through ``Year-2``, which currently means 2022, 2023 and 2024". Em 2026 o plano
  gratuito NÃO dá a época atual (2026 = 2026/27): jogos, onzes e ausências por disputar ficam
  fora do alcance a custo zero. ``season`` é o ano de início ("season 2021 represents the
  2021/22 season"). Premier League = ``league=39`` (mesmo guia).
* O mesmo guia: um pedido ``/fixtures`` com ``id`` traz ``events``, ``lineups``, ``statistics``
  e ``players``; ``ids`` (até 20) "if your plan supports the ``ids`` parameter".

# TODO [VERIFY]: limite de pedidos por minuto do plano gratuito (os cabeçalhos
#   ``X-RateLimit-Limit``/``Remaining`` dão-no em cada resposta; não está na página de preços);
#   impacto: risco de bloqueio pela firewall. O balde da configuração é conservador (política).
#   Fonte: cabeçalhos de uma resposta real e o painel dashboard.api-football.com.
# TODO [VERIFY]: texto e forma do erro "época fora do plano" e se esse pedido conta na quota
#   diária; impacto: o orquestrador trata qualquer ``errors`` não vazio num pedido de jogos como
#   bloqueio da liga/época (recuo de 24 h) e mostra o texto devolvido. Fonte: resposta real.
# TODO [VERIFY]: forma do campo ``errors`` quando não vazio e status HTTP ao esgotar a quota ou
#   o limite por minuto (a documentação só mostra ``"errors": []``); impacto: classificação de
#   quota/ritmo. O adaptador trata qualquer ``errors`` não vazio como erro e usa os cabeçalhos
#   ``*-remaining = 0`` como sinal. Fonte: uma resposta real com quota esgotada.
# TODO [VERIFY]: se ``score.fulltime`` em ``AET``/``PEN`` é o resultado aos 90'; impacto:
#   liquidação. Só ``FT`` gera resultados; ``AET``/``PEN`` são recusados. Fonte: resposta real.
# TODO [VERIFY]: existência e nome de uma estatística de golos esperados em
#   ``/fixtures/statistics`` (não documentada); impacto: sem ela, esta fonte não alimenta
#   ``xg_strength``. ``xg_stat_type`` fica ``None`` até ser confirmado. Fonte: resposta real de
#   uma liga principal e changelog oficial.
# TODO [VERIFY]: se ``shots.total``/``passes.key`` ``null`` em ``/fixtures/players`` significa 0 ou
#   "sem dados" (o exemplo oficial traz ``0`` nesses campos mas ``null`` noutros); impacto: um
#   ``null`` tratado como 0 subestimaria o peso ofensivo do jogador. Aqui ``null`` = sem dados
#   (``attack_involvement`` vazio → ``PLAYER_DATA_MISSING``). Fonte: respostas reais de jogos FT.
# TODO [VERIFY]: se ``player.id`` dos onzes pode vir ``null`` (jogadores sem ficha); impacto: o
#   jogador não entra no onze confirmado. Aqui é recusado com relatório. Fonte: respostas reais.
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime
from typing import Final

from pydantic import BaseModel, ConfigDict, ValidationError

from evquant.core_contracts.errors import (
    CausalityViolationError,
    ConfigurationError,
    SourcePayloadError,
)
from evquant.core_contracts.schemas import (
    AvailabilityStatus,
    ContextKind,
    SourceContextRecord,
    SourceFixtureRecord,
    SourcePlayerStatsRecord,
    SourceResultRecord,
)
from evquant.core_contracts.timeutils import UtcDatetime, effective_ts, ensure_utc
from evquant.ingestion_cache.ports import (
    HttpRequest,
    HttpResponse,
    ParseReport,
    QuotaObservation,
    RejectedRow,
    ResponseClass,
    ResponseKind,
)

SOURCE_ID: Final = "api_football"
BASE_URL: Final = "https://v3.football.api-sports.io"
API_KEY_HEADER: Final = "x-apisports-key"
DAY_LIMIT_HEADER: Final = "x-ratelimit-requests-limit"
DAY_REMAINING_HEADER: Final = "x-ratelimit-requests-remaining"
MINUTE_LIMIT_HEADER: Final = "x-ratelimit-limit"
MINUTE_REMAINING_HEADER: Final = "x-ratelimit-remaining"
MAX_IDS: Final = 20
FINISHED_REGULAR: Final = "FT"
FINISHED_EXTRA: Final = frozenset({"AET", "PEN"})
NOT_PLAYED: Final = frozenset({"PST", "CANC", "ABD", "AWD", "WO", "TBD"})
DOCUMENTED_STATISTICS: Final = frozenset(
    {
        "Shots on Goal",
        "Shots off Goal",
        "Shots insidebox",
        "Shots outsidebox",
        "Total Shots",
        "Blocked Shots",
        "Fouls",
        "Corner Kicks",
        "Offsides",
        "Ball Possession",
        "Yellow Cards",
        "Red Cards",
        "Goalkeeper Saves",
        "Total passes",
        "Passes accurate",
        "Passes %",
    }
)


class _Lenient(BaseModel):
    """Fronteira externa: campos novos da API são ignorados, os usados são validados."""

    model_config = ConfigDict(extra="ignore", frozen=True)


class _Status(_Lenient):
    short: str


class _FixtureInfo(_Lenient):
    id: int
    date: UtcDatetime
    timestamp: int
    status: _Status


class _League(_Lenient):
    id: int
    season: int


class _Team(_Lenient):
    id: int
    name: str


class _Teams(_Lenient):
    home: _Team
    away: _Team


class _Score(_Lenient):
    home: int | None = None
    away: int | None = None


class _Scores(_Lenient):
    fulltime: _Score


class _FixtureItem(_Lenient):
    fixture: _FixtureInfo
    league: _League
    teams: _Teams
    score: _Scores


class _StatValue(_Lenient):
    type: str
    value: int | float | str | None = None


class _TeamStats(_Lenient):
    team: _Team
    statistics: list[_StatValue]


class _Player(_Lenient):
    id: int
    name: str
    type: str
    reason: str | None = None


class _InjuryFixture(_Lenient):
    id: int


class _Injury(_Lenient):
    player: _Player
    team: _Team
    fixture: _InjuryFixture


INJURY_STATUS: Final = {
    "Missing Fixture": AvailabilityStatus.OUT,
    "Questionable": AvailabilityStatus.DOUBTFUL,
}


class _LineupPlayer(_Lenient):
    id: int | None = None
    name: str


class _LineupEntry(_Lenient):
    player: _LineupPlayer


class _Lineup(_Lenient):
    team: _Team
    startXI: list[_LineupEntry]  # noqa: N815 (nome do campo na API)
    substitutes: list[_LineupEntry]


class _Games(_Lenient):
    minutes: int | None = None


class _Shots(_Lenient):
    total: int | None = None


class _Passes(_Lenient):
    key: int | None = None


class _PlayerStatBlock(_Lenient):
    games: _Games
    shots: _Shots | None = None
    passes: _Passes | None = None


class _StatsPlayer(_Lenient):
    id: int
    name: str


class _PlayerStats(_Lenient):
    player: _StatsPlayer
    statistics: list[_PlayerStatBlock]


class _TeamPlayers(_Lenient):
    team: _Team
    players: list[_PlayerStats]


@dataclass(frozen=True, slots=True)
class TeamStatistic:
    """Uma estatística de equipa num jogo (``value`` em número; ``"32%"`` → 32.0)."""

    source_event_id: str
    team_alias: str
    type: str
    value: float | None
    fetched_at_utc: datetime


def competition_alias(league_id: int, season: int) -> str:
    """Alias nativo de competição: ``"<league>"`` (a época não muda a competição)."""
    if league_id <= 0 or season <= 0:
        raise ConfigurationError(f"liga/época inválidas: {league_id}/{season}")
    return str(league_id)


def _header_int(response: HttpResponse, name: str) -> int | None:
    raw = response.header(name)
    if raw is None:
        return None
    try:
        value = float(raw)
    except ValueError:
        return None
    return int(value) if math.isfinite(value) and value >= 0 and value.is_integer() else None


def _errors_present(body: bytes) -> str | None:
    """Texto dos ``errors`` se o envelope os trouxer (lista ou objeto não vazios)."""
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None
    if not isinstance(payload, dict):
        return None
    errors = payload.get("errors")
    if isinstance(errors, list | dict) and errors:
        return json.dumps(errors, ensure_ascii=False, sort_keys=True)[:300]
    return None


def _ids_param(ids: Sequence[str]) -> str:
    if not ids or len(ids) > MAX_IDS:
        raise ConfigurationError(f"entre 1 e {MAX_IDS} ids por pedido, recebido {len(ids)}")
    if any(not i.isdigit() for i in ids) or len(set(ids)) != len(ids):
        raise ConfigurationError(f"ids têm de ser inteiros distintos: {list(ids)}")
    return "-".join(ids)


@dataclass(frozen=True, slots=True)
class _Envelope:
    items: list[object]
    rejected: list[RejectedRow]


def _envelope(body: bytes, endpoint: str) -> _Envelope:
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise SourcePayloadError(f"resposta não é JSON: {exc}") from None
    if not isinstance(payload, dict) or not isinstance(payload.get("response"), list):
        raise SourcePayloadError("envelope sem lista 'response'")
    if payload.get("get") != endpoint:
        raise SourcePayloadError(f"envelope de {payload.get('get')!r}, esperado {endpoint!r}")
    errors = payload.get("errors")
    if isinstance(errors, list | dict) and errors:
        raise SourcePayloadError(f"API devolveu erros: {json.dumps(errors, ensure_ascii=False)}")
    rejected: list[RejectedRow] = []
    paging = payload.get("paging")
    if isinstance(paging, dict):
        current, total = paging.get("current"), paging.get("total")
        if isinstance(current, int) and isinstance(total, int) and total > current:
            rejected.append(
                RejectedRow(
                    "paging",
                    f"resposta paginada ({current}/{total}): páginas seguintes não pedidas",
                )
            )
    items: list[object] = list(payload["response"])
    return _Envelope(items, rejected)


class ApiFootballAdapter:
    """Pedidos e interpretação da API-Football v3 (puro: sem I/O)."""

    def __init__(self, *, api_key: str, xg_stat_type: str | None = None) -> None:
        if not api_key.strip():
            raise ConfigurationError("api_key vazia")
        if xg_stat_type is not None and not xg_stat_type.strip():
            raise ConfigurationError("xg_stat_type vazio")
        self._api_key = api_key
        self._xg_stat_type = xg_stat_type

    def __repr__(self) -> str:
        return f"ApiFootballAdapter(api_key=***, xg_stat_type={self._xg_stat_type!r})"

    @property
    def source_id(self) -> str:
        return SOURCE_ID

    @property
    def xg_stat_type(self) -> str | None:
        return self._xg_stat_type

    # ------------------------------------------------------------------ pedidos

    def _request(self, path: str, params: list[tuple[str, str]]) -> HttpRequest:
        return HttpRequest(
            url=f"{BASE_URL}/{path}",
            params=tuple(params),
            headers=((API_KEY_HEADER, self._api_key),),
            secret_headers=frozenset({API_KEY_HEADER}),
        )

    def build_status_request(self) -> HttpRequest:
        """``GET /status``: plano e consumo; "não conta para a quota diária" (custo 0)."""
        return self._request("status", [])

    def build_fixtures_request(
        self,
        *,
        league_id: int,
        season: int,
        date_from: date | None = None,
        date_to: date | None = None,
    ) -> HttpRequest:
        """Jogos de uma liga e época (opcionalmente entre duas datas), em UTC."""
        competition_alias(league_id, season)
        params = [("league", str(league_id)), ("season", str(season))]
        if (date_from is None) != (date_to is None):
            raise ConfigurationError("from e to vão juntos")
        if date_from is not None and date_to is not None:
            if date_to < date_from:
                raise ConfigurationError(f"intervalo invertido: {date_from} > {date_to}")
            params += [("from", date_from.isoformat()), ("to", date_to.isoformat())]
        params.append(("timezone", "UTC"))
        return self._request("fixtures", params)

    def build_fixtures_by_ids_request(self, source_event_ids: Sequence[str]) -> HttpRequest:
        return self._request("fixtures", [("ids", _ids_param(source_event_ids))])

    def build_statistics_request(self, source_event_id: str) -> HttpRequest:
        return self._request("fixtures/statistics", [("fixture", _ids_param([source_event_id]))])

    def build_context_request(self, source_event_ids: Sequence[str]) -> HttpRequest:
        """Ausências (``/injuries``) de até 20 jogos."""
        return self._request("injuries", [("ids", _ids_param(source_event_ids))])

    def build_lineups_request(self, source_event_id: str) -> HttpRequest:
        """Onzes de um jogo (``/fixtures/lineups``; publicados 20–40 min antes do início)."""
        return self._request("fixtures/lineups", [("fixture", _ids_param([source_event_id]))])

    def build_players_request(self, source_event_id: str) -> HttpRequest:
        """Estatísticas por jogador de um jogo (``/fixtures/players``)."""
        return self._request("fixtures/players", [("fixture", _ids_param([source_event_id]))])

    def request_cost(self, request: HttpRequest) -> int:
        """Cada pedido conta 1 na quota diária (``/status`` não conta)."""
        return 0 if request.url.endswith("/status") else 1

    # ------------------------------------------------------------------ respostas

    def classify(self, response: HttpResponse) -> ResponseClass:
        day_left = _header_int(response, DAY_REMAINING_HEADER)
        minute_left = _header_int(response, MINUTE_REMAINING_HEADER)
        errors = _errors_present(response.body)
        if response.status in (200, 204) and errors is None:
            return ResponseClass(ResponseKind.OK)
        if day_left == 0:
            return ResponseClass(ResponseKind.QUOTA_EXHAUSTED, detail=errors or "quota diária")
        if minute_left == 0 or response.status == 429:
            return ResponseClass(ResponseKind.RATE_LIMITED, retry_after_s=60.0, detail="minuto")
        if response.status == 499 or response.status >= 500:
            return ResponseClass(ResponseKind.SERVER_ERROR, detail=str(response.status))
        return ResponseClass(ResponseKind.CLIENT_ERROR, detail=errors or str(response.status))

    def quota_observation(self, response: HttpResponse) -> QuotaObservation | None:
        remaining = _header_int(response, DAY_REMAINING_HEADER)
        limit = _header_int(response, DAY_LIMIT_HEADER)
        if remaining is None and limit is None:
            return None
        used = limit - remaining if limit is not None and remaining is not None else None
        return QuotaObservation(
            remaining=remaining,
            limit=limit,
            used=used if used is None or used >= 0 else None,
        )

    def _fixture_items(
        self, body: bytes
    ) -> tuple[list[tuple[_FixtureItem, SourceFixtureRecord]], list[RejectedRow]]:
        env = _envelope(body, "fixtures")
        rejected = list(env.rejected)
        out: list[tuple[_FixtureItem, SourceFixtureRecord]] = []
        for index, raw in enumerate(env.items):
            try:
                item = _FixtureItem.model_validate(raw)
            except ValidationError as exc:
                rejected.append(RejectedRow(f"jogo #{index}", f"jogo inválido: {exc}"))
                continue
            where = f"jogo {item.fixture.id}"
            stamp = datetime.fromtimestamp(item.fixture.timestamp, tz=UTC)
            if stamp != item.fixture.date:
                rejected.append(RejectedRow(where, "date e timestamp não coincidem"))
                continue
            try:
                record = SourceFixtureRecord(
                    source=SOURCE_ID,
                    source_event_id=str(item.fixture.id),
                    competition_alias=competition_alias(item.league.id, item.league.season),
                    home_alias=item.teams.home.name,
                    away_alias=item.teams.away.name,
                    kickoff_utc=item.fixture.date,
                )
            except (ValidationError, ConfigurationError) as exc:
                rejected.append(RejectedRow(where, f"jogo inválido: {exc}"))
                continue
            out.append((item, record))
        return out, rejected

    def parse_fixtures(
        self, body: bytes, *, fetched_at_utc: datetime
    ) -> ParseReport[SourceFixtureRecord]:
        """Jogos por disputar ou disputados; adiados/cancelados/sem data contam em ``skipped``."""
        ensure_utc(fetched_at_utc, field="fetched_at_utc")
        items, rejected = self._fixture_items(body)
        kept = [rec for item, rec in items if item.fixture.status.short not in NOT_PLAYED]
        return ParseReport(
            records=tuple(kept), rejected=tuple(rejected), skipped=len(items) - len(kept)
        )

    def parse_results(
        self, body: bytes, *, fetched_at_utc: datetime
    ) -> ParseReport[SourceResultRecord]:
        """Resultados aos 90' dos jogos ``FT`` (``effective_ts = fetched_at``)."""
        fetched = ensure_utc(fetched_at_utc, field="fetched_at_utc")
        items, rejected = self._fixture_items(body)
        results: list[SourceResultRecord] = []
        skipped = 0
        for item, fixture in items:
            status = item.fixture.status.short
            where = f"jogo {item.fixture.id}"
            if status in FINISHED_EXTRA:
                rejected.append(RejectedRow(where, f"{status}: resultado aos 90' por confirmar"))
                continue
            if status != FINISHED_REGULAR:
                skipped += 1
                continue
            home, away = item.score.fulltime.home, item.score.fulltime.away
            if home is None or away is None:
                rejected.append(RejectedRow(where, "FT sem score.fulltime"))
                continue
            stamp = effective_ts(fetched)
            try:
                results.append(
                    SourceResultRecord(
                        fixture=fixture,
                        home_goals=home,
                        away_goals=away,
                        fetched_at_utc=fetched,
                        effective_ts_utc=stamp.effective_ts_utc,
                        flags=tuple(stamp.flags),
                    )
                )
            except (ValidationError, CausalityViolationError) as exc:
                rejected.append(RejectedRow(where, f"resultado inválido: {exc}"))
        return ParseReport(records=tuple(results), rejected=tuple(rejected), skipped=skipped)

    def parse_statistics(
        self, body: bytes, *, source_event_id: str, fetched_at_utc: datetime
    ) -> ParseReport[TeamStatistic]:
        """Estatísticas documentadas (e ``xg_stat_type``, se configurado); outras: ``skipped``."""
        fetched = ensure_utc(fetched_at_utc, field="fetched_at_utc")
        env = _envelope(body, "fixtures/statistics")
        rejected = list(env.rejected)
        wanted = set(DOCUMENTED_STATISTICS)
        if self._xg_stat_type is not None:
            wanted.add(self._xg_stat_type)
        out: list[TeamStatistic] = []
        skipped = 0
        for index, raw in enumerate(env.items):
            try:
                team = _TeamStats.model_validate(raw)
            except ValidationError as exc:
                rejected.append(RejectedRow(f"equipa #{index}", f"bloco inválido: {exc}"))
                continue
            for stat in team.statistics:
                if stat.type not in wanted:
                    skipped += 1
                    continue
                try:
                    value = _stat_number(stat.value)
                except ValueError as exc:
                    rejected.append(RejectedRow(f"{team.team.name}/{stat.type}", str(exc)))
                    continue
                out.append(
                    TeamStatistic(source_event_id, team.team.name, stat.type, value, fetched)
                )
        return ParseReport(records=tuple(out), rejected=tuple(rejected), skipped=skipped)

    def parse_context(
        self,
        body: bytes,
        *,
        fetched_at_utc: datetime,
        fixtures: Mapping[str, SourceFixtureRecord],
    ) -> ParseReport[SourceContextRecord]:
        """Ausências → ``INJURY`` (``detail`` = tipo e motivo). O item de ``/injuries`` não traz
        as duas equipas, por isso o jogo vem de ``fixtures`` (id da fonte → jogo já lido)."""
        fetched = ensure_utc(fetched_at_utc, field="fetched_at_utc")
        env = _envelope(body, "injuries")
        rejected = list(env.rejected)
        out: list[SourceContextRecord] = []
        for index, raw in enumerate(env.items):
            try:
                injury = _Injury.model_validate(raw)
            except ValidationError as exc:
                rejected.append(RejectedRow(f"ausência #{index}", f"item inválido: {exc}"))
                continue
            fixture = fixtures.get(str(injury.fixture.id))
            where = f"jogo {injury.fixture.id}/{injury.player.name}"
            if fixture is None:
                rejected.append(RejectedRow(where, "jogo desconhecido (ler /fixtures antes)"))
                continue
            if injury.team.name not in (fixture.home_alias, fixture.away_alias):
                rejected.append(RejectedRow(where, f"equipa {injury.team.name!r} fora do jogo"))
                continue
            detail = injury.player.type + (
                f": {injury.player.reason}" if injury.player.reason else ""
            )
            status = INJURY_STATUS.get(injury.player.type)
            if status is None:
                rejected.append(RejectedRow(where, f"tipo não documentado {injury.player.type!r}"))
                continue
            stamp = effective_ts(fetched)
            try:
                out.append(
                    SourceContextRecord(
                        fixture=fixture,
                        kind=ContextKind.INJURY,
                        team_alias=injury.team.name,
                        player_alias=str(injury.player.id),
                        player_name=injury.player.name,
                        status=status,
                        detail=detail,
                        source_ts_utc=None,
                        fetched_at_utc=fetched,
                        effective_ts_utc=stamp.effective_ts_utc,
                        flags=tuple(stamp.flags),
                    )
                )
            except ValidationError as exc:
                rejected.append(RejectedRow(where, f"ausência inválida: {exc}"))
        return ParseReport(records=tuple(out), rejected=tuple(rejected))

    def parse_lineups(
        self, body: bytes, *, fixture: SourceFixtureRecord, fetched_at_utc: datetime
    ) -> ParseReport[SourceContextRecord]:
        """Onzes → ``LINEUP`` com ``STARTING`` (``startXI``) ou ``BENCH`` (``substitutes``).

        ``player_alias`` = id do jogador na API. Um onze lido depois do kickoff é recusado:
        não serve para decidir antes do jogo."""
        fetched = ensure_utc(fetched_at_utc, field="fetched_at_utc")
        env = _envelope(body, "fixtures/lineups")
        rejected = list(env.rejected)
        if fetched >= fixture.kickoff_utc:
            rejected.append(RejectedRow("onze", "lido depois do kickoff: inútil para decidir"))
            return ParseReport(records=(), rejected=tuple(rejected))
        out: list[SourceContextRecord] = []
        stamp = effective_ts(fetched)
        for index, raw in enumerate(env.items):
            try:
                lineup = _Lineup.model_validate(raw)
            except ValidationError as exc:
                rejected.append(RejectedRow(f"onze #{index}", f"bloco inválido: {exc}"))
                continue
            team = lineup.team.name
            if team not in (fixture.home_alias, fixture.away_alias):
                rejected.append(RejectedRow(f"onze {team}", "equipa fora do jogo"))
                continue
            entries = [(e, AvailabilityStatus.STARTING) for e in lineup.startXI]
            entries += [(e, AvailabilityStatus.BENCH) for e in lineup.substitutes]
            for entry, status in entries:
                where = f"onze {team}/{entry.player.name}"
                if entry.player.id is None:
                    rejected.append(RejectedRow(where, "jogador sem id"))
                    continue
                try:
                    out.append(
                        SourceContextRecord(
                            fixture=fixture,
                            kind=ContextKind.LINEUP,
                            team_alias=team,
                            player_alias=str(entry.player.id),
                            player_name=entry.player.name,
                            status=status,
                            source_ts_utc=None,
                            fetched_at_utc=fetched,
                            effective_ts_utc=stamp.effective_ts_utc,
                            flags=tuple(stamp.flags),
                        )
                    )
                except ValidationError as exc:
                    rejected.append(RejectedRow(where, f"registo inválido: {exc}"))
        return ParseReport(records=tuple(out), rejected=tuple(rejected))

    def parse_player_stats(
        self, body: bytes, *, result: SourceResultRecord, fetched_at_utc: datetime
    ) -> ParseReport[SourcePlayerStatsRecord]:
        """Minutos, remates e passes para remate por jogador de um jogo **terminado**.

        Recebe o resultado ``FT`` já lido (prova de que o jogo acabou: estatísticas de um jogo
        em curso seriam parciais) e recusa uma leitura anterior a esse resultado.
        ``effective_ts`` = momento da leitura. Jogadores sem ``statistics`` contam em
        ``skipped``."""
        fetched = ensure_utc(fetched_at_utc, field="fetched_at_utc")
        env = _envelope(body, "fixtures/players")
        rejected = list(env.rejected)
        fixture = result.fixture
        if fetched < result.effective_ts_utc:
            rejected.append(RejectedRow("jogadores", "lidos antes do resultado FT: parciais"))
            return ParseReport(records=(), rejected=tuple(rejected))
        stamp = effective_ts(fetched)
        out: list[SourcePlayerStatsRecord] = []
        skipped = 0
        for index, raw in enumerate(env.items):
            try:
                block = _TeamPlayers.model_validate(raw)
            except ValidationError as exc:
                rejected.append(RejectedRow(f"equipa #{index}", f"bloco inválido: {exc}"))
                continue
            team = block.team.name
            if team not in (fixture.home_alias, fixture.away_alias):
                rejected.append(RejectedRow(f"jogadores {team}", "equipa fora do jogo"))
                continue
            for item in block.players:
                if not item.statistics:
                    skipped += 1
                    continue
                stats = item.statistics[0]
                where = f"{team}/{item.player.name}"
                try:
                    out.append(
                        SourcePlayerStatsRecord(
                            fixture=fixture,
                            team_alias=team,
                            player_alias=str(item.player.id),
                            player_name=item.player.name,
                            minutes=stats.games.minutes,
                            shots_total=None if stats.shots is None else stats.shots.total,
                            key_passes=None if stats.passes is None else stats.passes.key,
                            fetched_at_utc=fetched,
                            effective_ts_utc=stamp.effective_ts_utc,
                            flags=tuple(stamp.flags),
                        )
                    )
                except (ValidationError, CausalityViolationError) as exc:
                    rejected.append(RejectedRow(where, f"estatística inválida: {exc}"))
        return ParseReport(records=tuple(out), rejected=tuple(rejected), skipped=skipped)


def _stat_number(value: int | float | str | None) -> float | None:
    """``None`` → ``None``; números finitos ≥ 0; ``"32%"`` → 32.0. O resto é recusado."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"valor booleano: {value!r}")
    if isinstance(value, str):
        text = value.strip()
        if not text.endswith("%"):
            raise ValueError(f"texto não percentual: {value!r}")
        try:
            number = float(text[:-1])
        except ValueError:
            raise ValueError(f"percentagem inválida: {value!r}") from None
    else:
        number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"valor fora do domínio: {value!r}")
    return number
