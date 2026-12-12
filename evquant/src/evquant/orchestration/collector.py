"""Um ciclo de recolha (casca imperativa): sonda → calendário → odds → CSV → API-Football.

Ordem e custos (plano gratuito):

1. The Odds API ``/v4/sports`` (custo 0): valida a chave e alinha o livro de quotas com o
   contador da fonte (:meth:`SqliteQuotaLedger.rebase_from_probe`).
2. ``/v4/sports/{liga}/events`` (custo 0) por liga, com TTL ``events_ttl``: calendário.
3. ``/v4/sports/{liga}/odds`` (custo ``mercados × ⌈casas/10⌉``) só para as ligas que
   :func:`plan_odds_snapshots` escolhe: há jogo no horizonte, a banda pede um snapshot novo e o
   ritmo mensal (ou a reserva, perto do início) o permite.
4. Football-Data (CSV gratuito): época atual com TTL curto, anteriores com TTL longo.
5. API-Football (só com chave): jogos da liga/época, ausências dos próximos jogos (``ids`` em
   grupos de 20) e onzes na janela antes do início; uma recusa (``errors`` não vazio) põe a
   liga em recuo ``blocked_backoff`` — é o que acontece com a época atual no plano gratuito.

Todos os pedidos passam pelo :class:`Fetcher` (breaker → rate limit → quota → envio → snapshot
SQLite append-only); um limite de ritmo local espera e tenta de novo (até ``max_wait_s``).
"""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Final

from evquant.core_contracts.errors import SourcePayloadError
from evquant.core_contracts.schemas import SourceFixtureRecord
from evquant.core_contracts.timeutils import Clock
from evquant.ingestion_cache.adapters.api_football import MAX_IDS
from evquant.ingestion_cache.adapters.api_football import SOURCE_ID as API_FOOTBALL
from evquant.ingestion_cache.adapters.football_data_csv import SOURCE_ID as FOOTBALL_DATA
from evquant.ingestion_cache.adapters.the_odds_api import SOURCE_ID as THE_ODDS_API
from evquant.ingestion_cache.breaker import SqliteCircuitBreaker
from evquant.ingestion_cache.collection_plan import (
    Job,
    JobBudget,
    JobPlan,
    LeagueOddsState,
    OddsPlan,
    plan_odds_snapshots,
    select_jobs,
)
from evquant.ingestion_cache.fetcher import Fetcher, FetchOutcome, FetchStatus
from evquant.ingestion_cache.ports import HttpRequest, HttpTransport, SourceClient
from evquant.ingestion_cache.quota import QuotaDecision, SqliteQuotaLedger
from evquant.ingestion_cache.rate_limiter import SqliteRateLimiter
from evquant.ingestion_cache.sqlite_store import SqliteStore
from evquant.orchestration.settings import LeagueSettings, OrchestratorSettings, Secrets
from evquant.orchestration.sources import (
    Sources,
    api_football_season,
    apif_fixtures_request,
    build_sources,
    events_request,
    fd_request,
    fd_seasons,
    odds_request,
)

MAX_RATE_RETRIES: Final = 3
CLIENT_ERROR_PREFIX: Final = "client_error"


@dataclass(frozen=True, slots=True)
class FetchLine:
    source: str
    label: str
    status: str
    detail: str = ""


@dataclass(frozen=True, slots=True)
class CycleReport:
    started_at_utc: datetime
    lines: tuple[FetchLine, ...]
    odds_plan: OddsPlan | None
    job_plan: JobPlan | None
    notes: tuple[str, ...]

    @property
    def new_data(self) -> bool:
        return any(line.status == FetchStatus.STORED.value for line in self.lines)


@dataclass(frozen=True, slots=True)
class Preview:
    """O que um ciclo faria agora (sem pedidos), para ``status``."""

    now_utc: datetime
    odds_plan: OddsPlan | None
    job_plan: JobPlan
    quotas: dict[str, QuotaDecision]
    notes: tuple[str, ...] = field(default=())


def latest_body(store: SqliteStore, source: str, request_key: str) -> tuple[bytes, datetime] | None:
    observations = store.observations(source, request_key)
    if not observations:
        return None
    last = observations[-1]
    return store.snapshot(last.snapshot_seq_id).body, last.fetched_at_utc


def _response_items(body: bytes) -> int:
    """Itens de ``response`` num envelope da API-Football (0 se não for interpretável)."""
    try:
        payload = json.loads(body)
    except (UnicodeDecodeError, json.JSONDecodeError):
        return 0
    if isinstance(payload, dict) and isinstance(payload.get("response"), list):
        return len(payload["response"])
    return 0


class Collector:
    def __init__(
        self,
        *,
        settings: OrchestratorSettings,
        secrets: Secrets,
        store: SqliteStore,
        transport: HttpTransport,
        clock: Clock,
        sleep: Callable[[float], None],
        max_wait_s: float = 30.0,
    ) -> None:
        if max_wait_s < 0:
            raise ValueError("max_wait_s tem de ser >= 0")
        ingestion = settings.ingestion
        self._settings = settings
        self._store = store
        self._clock = clock
        self._sleep = sleep
        self._max_wait_s = max_wait_s
        self._quota = SqliteQuotaLedger(store, ingestion.quotas())
        self._fetcher = Fetcher(
            store=store,
            transport=transport,
            limiter=SqliteRateLimiter(store, ingestion.buckets()),
            quota=self._quota,
            breaker=SqliteCircuitBreaker(store, ingestion.breakers()),
            clock=clock,
            timeout_s=ingestion.timeout_s,
        )
        self._breaker_view = SqliteCircuitBreaker(store, ingestion.breakers())
        self._sources: Sources = build_sources(settings, secrets)

    @property
    def sources(self) -> Sources:
        return self._sources

    # ------------------------------------------------------------------ envio

    def _fetch(
        self,
        client: SourceClient,
        request: HttpRequest,
        label: str,
        lines: list[FetchLine],
        *,
        high_priority: bool = False,
    ) -> FetchOutcome:
        outcome = self._fetcher.fetch(client, request, high_priority=high_priority)
        retries = 0
        while (
            outcome.status is FetchStatus.SKIPPED_RATE_LIMIT
            and retries < MAX_RATE_RETRIES
            and outcome.retry_after_s is not None
            and outcome.retry_after_s <= self._max_wait_s
        ):
            self._sleep(outcome.retry_after_s)
            retries += 1
            outcome = self._fetcher.fetch(client, request, high_priority=high_priority)
        detail = ""
        if not outcome.ok:
            attempt = self._store.last_attempt(client.source_id, request.request_key())
            detail = "" if attempt is None else attempt.detail[:240]
        lines.append(FetchLine(client.source_id, label, outcome.status.value, detail))
        return outcome

    def _budget(self, source: str, now: datetime) -> tuple[QuotaDecision, int]:
        decision = self._quota.status(source, now)
        reserve = self._settings.ingestion.source(source).quota.reserve_high_priority
        return decision, reserve

    # ------------------------------------------------------------------ The Odds API

    def _odds_leagues(self) -> list[LeagueSettings]:
        return [lg for lg in self._settings.leagues if lg.the_odds_api is not None]

    def _kickoffs(self, sport: str) -> tuple[datetime, ...]:
        """Kickoffs conhecidos: último calendário grátis + último snapshot de odds."""
        out: set[datetime] = set()
        for request in (
            events_request(self._sources, sport),
            odds_request(self._sources, self._settings, sport),
        ):
            found = latest_body(self._store, THE_ODDS_API, request.request_key())
            if found is None:
                continue
            body, fetched = found
            try:
                report = self._sources.odds.parse_fixtures(body, fetched_at_utc=fetched)
            except SourcePayloadError:
                continue
            out.update(r.kickoff_utc for r in report.records)
        return tuple(sorted(out))

    def plan_odds(self, now: datetime) -> OddsPlan:
        cfg = self._settings.the_odds_api
        states = []
        for order, league in enumerate(self._odds_leagues()):
            sport = league.the_odds_api
            if sport is None:
                continue
            key = odds_request(self._sources, self._settings, sport).request_key()
            states.append(
                LeagueOddsState(
                    sport_key=sport,
                    kickoffs_utc=self._kickoffs(sport),
                    last_snapshot_utc=self._store.last_success_at(THE_ODDS_API, key),
                    order=order,
                )
            )
        decision, reserve = self._budget(THE_ODDS_API, now)
        limit = max(1, decision.limit)
        return plan_odds_snapshots(
            states,
            now,
            policy=cfg.policy(),
            cost=cfg.snapshot_cost(),
            used=decision.used,
            limit=limit,
            reserve=min(reserve, limit - 1),
            max_per_cycle=cfg.max_per_cycle,
        )

    def _collect_odds(self, now: datetime, lines: list[FetchLine], notes: list[str]) -> OddsPlan:
        odds = self._sources.odds
        probe = self._fetch(odds, odds.build_sports_request(), "sonda /sports (grátis)", lines)
        if probe.status is FetchStatus.FAILED_HTTP and probe.http_status in (401, 403):
            notes.append("The Odds API recusou a chave (401/403): confirma THE_ODDS_API_KEY")
        for league in self._odds_leagues():
            sport = league.the_odds_api
            if sport is None:
                continue
            request = events_request(self._sources, sport)
            last = self._store.last_success_at(THE_ODDS_API, request.request_key())
            if last is None or now - last >= self._settings.the_odds_api.events_ttl:
                self._fetch(odds, request, f"calendário {sport} (grátis)", lines)
        plan = self.plan_odds(self._clock.now_utc())
        for planned in plan.selected:
            self._fetch(
                odds,
                odds_request(self._sources, self._settings, planned.sport_key),
                f"odds {planned.sport_key} [{planned.band.name}, {planned.cost} créd.]",
                lines,
                high_priority=planned.band.high_priority,
            )
        return plan

    # ------------------------------------------------------------------ tarefas com TTL

    def _job(
        self,
        source: str,
        request: HttpRequest,
        label: str,
        *,
        priority: int,
        ttl: timedelta,
        backoff: timedelta,
        high_priority: bool = False,
        cost: int = 1,
    ) -> Job:
        key = request.request_key()
        attempt = self._store.last_attempt(source, key)
        failure = None
        if attempt is not None and attempt.outcome == "failed":
            failure = attempt.fetched_at_utc
        return Job(
            source=source,
            key=key,
            label=label,
            priority=priority,
            ttl=ttl,
            last_success_utc=self._store.last_success_at(source, key),
            last_failure_utc=failure,
            failure_backoff=backoff,
            cost=cost,
            high_priority=high_priority,
        )

    def _fd_jobs(self, now: datetime) -> list[tuple[Job, SourceClient, HttpRequest]]:
        cfg = self._settings.football_data
        if not cfg.enabled:
            return []
        out: list[tuple[Job, SourceClient, HttpRequest]] = []
        for league in self._settings.leagues:
            if league.football_data is None:
                continue
            for index, season in enumerate(fd_seasons(self._settings, now.date())):
                request = fd_request(self._sources, league, season)
                ttl = cfg.current_ttl if index == 0 else cfg.previous_ttl
                label = f"CSV {league.football_data} {season}/{(season + 1) % 100:02d}"
                job = self._job(
                    FOOTBALL_DATA,
                    request,
                    label,
                    priority=2 if index == 0 else 3,
                    ttl=ttl,
                    backoff=timedelta(hours=24),
                )
                out.append((job, self._sources.football_data, request))
        return out

    def apif_fixtures(self, league: LeagueSettings, season: int) -> list[SourceFixtureRecord]:
        request = apif_fixtures_request(self._sources, league, season)
        found = latest_body(self._store, API_FOOTBALL, request.request_key())
        if found is None:
            return []
        body, fetched = found
        try:
            return list(
                self._sources.api_football.parse_fixtures(body, fetched_at_utc=fetched).records
            )
        except SourcePayloadError:
            return []

    def apif_notes(self, now: datetime) -> list[str]:
        """Ligas cuja época a API-Football recusou (último pedido de jogos com ``errors``)."""
        if not self._sources.api_football_live:
            return []
        season = api_football_season(self._settings, now.date())
        notes = []
        for league in self._settings.leagues:
            if league.api_football is None:
                continue
            key = apif_fixtures_request(self._sources, league, season).request_key()
            attempt = self._store.last_attempt(API_FOOTBALL, key)
            if (
                attempt is not None
                and attempt.outcome == "failed"
                and attempt.detail.startswith(CLIENT_ERROR_PREFIX)
            ):
                notes.append(
                    f"API-Football recusou a liga {league.api_football} época {season} "
                    f"({attempt.detail[:160]}); no plano gratuito só há épocas antigas — "
                    f"nova tentativa daqui a {self._settings.api_football.blocked_backoff}"
                )
        return notes

    def _apif_jobs(self, now: datetime) -> list[tuple[Job, SourceClient, HttpRequest]]:
        cfg = self._settings.api_football
        if not self._sources.api_football_live:
            return []
        apif = self._sources.api_football
        season = api_football_season(self._settings, now.date())
        out: list[tuple[Job, SourceClient, HttpRequest]] = []
        upcoming: list[SourceFixtureRecord] = []
        for league in self._settings.leagues:
            if league.api_football is None:
                continue
            request = apif_fixtures_request(self._sources, league, season)
            job = self._job(
                API_FOOTBALL,
                request,
                f"jogos liga {league.api_football} época {season}",
                priority=2,
                ttl=cfg.fixtures_ttl,
                backoff=cfg.blocked_backoff,
            )
            out.append((job, apif, request))
            upcoming.extend(
                f
                for f in self.apif_fixtures(league, season)
                if timedelta(0) < f.kickoff_utc - now <= cfg.injuries_horizon
            )
        upcoming.sort(key=lambda f: (f.kickoff_utc, f.source_event_id or ""))
        ids = [f.source_event_id for f in upcoming if f.source_event_id is not None]
        for start in range(0, len(ids), MAX_IDS):
            chunk = sorted(ids[start : start + MAX_IDS], key=int)
            request = apif.build_context_request(chunk)
            job = self._job(
                API_FOOTBALL,
                request,
                f"ausências de {len(chunk)} jogos",
                priority=1,
                ttl=cfg.injuries_ttl,
                backoff=timedelta(hours=1),
            )
            out.append((job, apif, request))
        for fixture in upcoming:
            event_id = fixture.source_event_id
            if (
                event_id is None
                or not timedelta(0) < fixture.kickoff_utc - now <= cfg.lineup_window
            ):
                continue
            request = apif.build_lineups_request(event_id)
            found = latest_body(self._store, API_FOOTBALL, request.request_key())
            if found is not None and _response_items(found[0]) > 0:
                continue  # onze já publicado: não se volta a pedir
            job = self._job(
                API_FOOTBALL,
                request,
                f"onzes {fixture.home_alias}–{fixture.away_alias}",
                priority=0,
                ttl=cfg.lineups_ttl,
                backoff=cfg.lineups_ttl,
                high_priority=True,
            )
            out.append((job, apif, request))
        return out

    def plan_jobs(
        self, now: datetime
    ) -> tuple[JobPlan, dict[tuple[str, str], tuple[SourceClient, HttpRequest]]]:
        entries = self._fd_jobs(now) + self._apif_jobs(now)
        budgets = {}
        for source in sorted({job.source for job, _, _ in entries}):
            decision, reserve = self._budget(source, now)
            budgets[source] = JobBudget(decision.remaining, min(reserve, decision.remaining))
        plan = select_jobs([job for job, _, _ in entries], now, budgets=budgets)
        lookup = {(job.source, job.key): (client, request) for job, client, request in entries}
        return plan, lookup

    # ------------------------------------------------------------------ ciclo

    def run_cycle(self) -> CycleReport:
        started = self._clock.now_utc()
        lines: list[FetchLine] = []
        notes: list[str] = []
        odds_plan: OddsPlan | None = None
        if self._sources.odds_live:
            odds_plan = self._collect_odds(started, lines, notes)
        elif self._odds_leagues():
            notes.append("sem THE_ODDS_API_KEY: odds e calendário da The Odds API não recolhidos")
        job_plan, lookup = self.plan_jobs(self._clock.now_utc())
        for job in job_plan.selected:
            client, request = lookup[(job.source, job.key)]
            self._fetch(client, request, job.label, lines, high_priority=job.high_priority)
        notes.extend(self.apif_notes(self._clock.now_utc()))
        return CycleReport(
            started_at_utc=started,
            lines=tuple(lines),
            odds_plan=odds_plan,
            job_plan=job_plan,
            notes=tuple(notes),
        )

    def preview(self) -> Preview:
        now = self._clock.now_utc()
        notes = self.apif_notes(now)
        odds_plan = self.plan_odds(now) if self._odds_leagues() else None
        job_plan, _ = self.plan_jobs(now)
        quotas = {
            s.source_id: self._quota.status(s.source_id, now)
            for s in self._settings.ingestion.sources
        }
        if not self._sources.odds_live and self._odds_leagues():
            notes.append("sem THE_ODDS_API_KEY: só se lê o cache")
        return Preview(now, odds_plan, job_plan, quotas, tuple(notes))

    def breaker_states(self) -> dict[str, str]:
        return {
            s.source_id: self._breaker_view.snapshot(s.source_id).state.value
            for s in self._settings.ingestion.sources
        }


def summarize(lines: Sequence[FetchLine]) -> dict[str, int]:
    out: dict[str, int] = {}
    for line in lines:
        out[line.status] = out.get(line.status, 0) + 1
    return out
