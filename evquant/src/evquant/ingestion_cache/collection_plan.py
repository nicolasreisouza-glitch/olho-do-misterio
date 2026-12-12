"""Planeamento de recolhas para planos gratuitos (funções puras, sem I/O nem relógio).

Duas peças:

* :func:`plan_odds_snapshots` — snapshots de odds por liga com custo por pedido (The Odds API:
  mercados × regiões), escolhidos pela distância ao próximo jogo da liga e travados por um
  **ritmo mensal**: o consumo permitido cresce com o tempo decorrido no período da quota
  (``burst + quota útil × fração decorrida``), para que os créditos não acabem a meio do mês.
  A reserva de alta prioridade (snapshots perto do início, que dão a linha de fecho e o CLV)
  fica fora do ritmo.
* :func:`select_jobs` — tarefas com custo fixo e TTL próprio (API-Football, Football-Data):
  frescas, em recuo depois de uma falha, ou dentro do orçamento diário, por ordem determinística.

Os valores por omissão de :class:`OddsPolicy` são política deste sistema (dimensionada para
500 créditos/mês e 8 competições só com ``h2h``), não limites das fontes.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import StrEnum

from evquant.core_contracts.errors import ConfigurationError
from evquant.core_contracts.timeutils import ensure_utc

# --------------------------------------------------------------------------- odds com ritmo


@dataclass(frozen=True, slots=True)
class OddsBand:
    """Faixa ``0 < τ <= max_tau`` (τ = próximo kickoff da liga − agora) e o seu intervalo."""

    name: str
    max_tau: timedelta
    min_interval: timedelta
    priority: int
    high_priority: bool


def _default_bands() -> tuple[OddsBand, ...]:
    return (
        OddsBand("fecho", timedelta(minutes=75), timedelta(minutes=60), 0, True),
        OddsBand("curta", timedelta(hours=3), timedelta(hours=2), 1, True),
        OddsBand("media", timedelta(hours=12), timedelta(hours=6), 2, False),
        OddsBand("longa", timedelta(hours=36), timedelta(hours=12), 3, False),
    )


@dataclass(frozen=True, slots=True)
class OddsPolicy:
    """Bandas por ordem crescente de ``max_tau``; a última define o horizonte de recolha."""

    bands: tuple[OddsBand, ...] = field(default_factory=_default_bands)
    burst_fraction: float = 0.15
    reset_day: int = 1

    def __post_init__(self) -> None:
        if not self.bands:
            raise ConfigurationError("pelo menos uma banda")
        previous = timedelta(0)
        for band in self.bands:
            if band.max_tau <= previous:
                raise ConfigurationError("bandas com max_tau estritamente crescente e > 0")
            if band.min_interval <= timedelta(0):
                raise ConfigurationError(f"banda {band.name}: min_interval tem de ser > 0")
            previous = band.max_tau
        names = [b.name for b in self.bands]
        if len(set(names)) != len(names):
            raise ConfigurationError(f"nomes de banda repetidos: {names}")
        if not (math.isfinite(self.burst_fraction) and 0.0 <= self.burst_fraction <= 1.0):
            raise ConfigurationError(f"burst_fraction em [0, 1], recebido {self.burst_fraction}")
        if isinstance(self.reset_day, bool) or not 1 <= self.reset_day <= 28:
            raise ConfigurationError(f"reset_day em 1..28, recebido {self.reset_day!r}")

    @property
    def horizon(self) -> timedelta:
        return self.bands[-1].max_tau

    def band_for(self, tau: timedelta) -> OddsBand | None:
        """Banda de um τ; ``None`` se o jogo já começou ou está para lá do horizonte."""
        if tau <= timedelta(0):
            return None
        for band in self.bands:
            if tau <= band.max_tau:
                return band
        return None


def _shift_month(year: int, month: int, delta: int) -> tuple[int, int]:
    index = year * 12 + (month - 1) + delta
    return index // 12, index % 12 + 1


def quota_period_bounds(now_utc: datetime, reset_day: int) -> tuple[datetime, datetime]:
    """Período mensal ``[início, fim)`` que começa às 00:00 UTC do dia ``reset_day``."""
    now = ensure_utc(now_utc, field="now_utc")
    if isinstance(reset_day, bool) or not 1 <= reset_day <= 28:
        raise ConfigurationError(f"reset_day em 1..28, recebido {reset_day!r}")
    start = now.replace(day=reset_day, hour=0, minute=0, second=0, microsecond=0)
    if start > now:
        year, month = _shift_month(now.year, now.month, -1)
        start = start.replace(year=year, month=month)
    year, month = _shift_month(start.year, start.month, 1)
    return start, start.replace(year=year, month=month)


def pacing_cap(
    *,
    limit: int,
    reserve: int,
    period_start_utc: datetime,
    period_end_utc: datetime,
    now_utc: datetime,
    burst_fraction: float,
) -> int:
    """Consumo máximo permitido agora a recolhas normais (nunca toca na reserva).

    ``min(útil, ⌊burst × útil + fração_decorrida × útil⌋)`` com ``útil = limit − reserve``."""
    if limit <= 0 or not 0 <= reserve < limit:
        raise ConfigurationError(f"limit/reserve inválidos: {limit}/{reserve}")
    start = ensure_utc(period_start_utc, field="period_start_utc")
    end = ensure_utc(period_end_utc, field="period_end_utc")
    now = ensure_utc(now_utc, field="now_utc")
    if end <= start:
        raise ValueError("período vazio")
    usable = limit - reserve
    elapsed = min(1.0, max(0.0, (now - start) / (end - start)))
    return min(usable, math.floor(burst_fraction * usable + elapsed * usable))


@dataclass(frozen=True, slots=True)
class LeagueOddsState:
    """O que se sabe de uma liga agora: kickoffs do calendário grátis e o último snapshot."""

    sport_key: str
    kickoffs_utc: tuple[datetime, ...]
    last_snapshot_utc: datetime | None
    order: int = 0


class OddsSkip(StrEnum):
    NO_GAMES = "sem jogos no horizonte"
    FRESH = "snapshot recente"
    PACING = "ritmo mensal"
    QUOTA = "quota"
    MAX_PER_CYCLE = "limite por ciclo"


@dataclass(frozen=True, slots=True)
class PlannedOdds:
    sport_key: str
    band: OddsBand
    tau: timedelta
    cost: int


@dataclass(frozen=True, slots=True)
class SkippedOdds:
    sport_key: str
    reason: OddsSkip
    band: OddsBand | None = None


@dataclass(frozen=True, slots=True)
class OddsPlan:
    selected: tuple[PlannedOdds, ...]
    skipped: tuple[SkippedOdds, ...]
    used_before: int
    pacing_cap: int
    limit: int
    reserve: int


def plan_odds_snapshots(
    states: Sequence[LeagueOddsState],
    now_utc: datetime,
    *,
    policy: OddsPolicy,
    cost: int,
    used: int,
    limit: int,
    reserve: int,
    max_per_cycle: int | None = None,
) -> OddsPlan:
    """Que ligas fotografar agora, por ordem ``(prioridade da banda, nunca fotografada,
    mais atrasada, ordem na configuração, sport_key)``.

    Normal: só se ``consumo + custo <= ritmo``. Alta prioridade: até ``limit`` (usa a reserva).
    """
    now = ensure_utc(now_utc, field="now_utc")
    if isinstance(cost, bool) or not isinstance(cost, int) or cost < 1:
        raise ValueError(f"cost tem de ser inteiro >= 1, recebido {cost!r}")
    if used < 0:
        raise ValueError(f"used tem de ser >= 0, recebido {used}")
    if max_per_cycle is not None and max_per_cycle < 0:
        raise ValueError("max_per_cycle tem de ser >= 0")
    keys = [s.sport_key for s in states]
    if len(set(keys)) != len(keys):
        raise ValueError(f"ligas repetidas: {keys}")
    start, end = quota_period_bounds(now, policy.reset_day)
    cap = pacing_cap(
        limit=limit,
        reserve=reserve,
        period_start_utc=start,
        period_end_utc=end,
        now_utc=now,
        burst_fraction=policy.burst_fraction,
    )
    skipped: list[SkippedOdds] = []
    due: list[tuple[tuple[int, int, float, int, str], LeagueOddsState, OddsBand, timedelta]] = []
    for state in states:
        upcoming = [ensure_utc(k, field="kickoff_utc") for k in state.kickoffs_utc]
        upcoming = [k for k in upcoming if k > now]
        band = policy.band_for(min(upcoming) - now) if upcoming else None
        if band is None:
            skipped.append(SkippedOdds(state.sport_key, OddsSkip.NO_GAMES))
            continue
        tau = min(upcoming) - now
        if state.last_snapshot_utc is None:
            never, overdue = 0, math.inf
        else:
            age = now - ensure_utc(state.last_snapshot_utc, field="last_snapshot_utc")
            if timedelta(0) <= age < band.min_interval:
                skipped.append(SkippedOdds(state.sport_key, OddsSkip.FRESH, band))
                continue
            never, overdue = 1, (age - band.min_interval).total_seconds()
        sort_key = (band.priority, never, -overdue, state.order, state.sport_key)
        due.append((sort_key, state, band, tau))
    due.sort(key=lambda item: item[0])

    spent = used
    selected: list[PlannedOdds] = []
    for _, state, band, tau in due:
        if max_per_cycle is not None and len(selected) >= max_per_cycle:
            skipped.append(SkippedOdds(state.sport_key, OddsSkip.MAX_PER_CYCLE, band))
            continue
        ceiling = limit if band.high_priority else cap
        if spent + cost > ceiling:
            hard = limit if band.high_priority else limit - reserve
            reason = OddsSkip.QUOTA if spent + cost > hard else OddsSkip.PACING
            skipped.append(SkippedOdds(state.sport_key, reason, band))
            continue
        spent += cost
        selected.append(PlannedOdds(state.sport_key, band, tau, cost))
    return OddsPlan(
        selected=tuple(selected),
        skipped=tuple(skipped),
        used_before=used,
        pacing_cap=cap,
        limit=limit,
        reserve=reserve,
    )


# --------------------------------------------------------------------------- tarefas com TTL


@dataclass(frozen=True, slots=True)
class Job:
    """Um pedido repetível com TTL próprio (``key`` = ``request_key`` do pedido)."""

    source: str
    key: str
    label: str
    priority: int
    ttl: timedelta
    last_success_utc: datetime | None = None
    last_failure_utc: datetime | None = None
    failure_backoff: timedelta = timedelta(0)
    cost: int = 1
    high_priority: bool = False

    def __post_init__(self) -> None:
        if self.ttl <= timedelta(0):
            raise ValueError(f"{self.label}: ttl tem de ser > 0")
        if self.failure_backoff < timedelta(0):
            raise ValueError(f"{self.label}: failure_backoff tem de ser >= 0")
        if isinstance(self.cost, bool) or not isinstance(self.cost, int) or self.cost < 0:
            raise ValueError(f"{self.label}: cost tem de ser inteiro >= 0")


@dataclass(frozen=True, slots=True)
class JobBudget:
    remaining: int
    reserve_high_priority: int = 0


class JobSkip(StrEnum):
    FRESH = "recente"
    BACKOFF = "recuo depois de falha"
    BUDGET = "orçamento"


@dataclass(frozen=True, slots=True)
class SkippedJob:
    job: Job
    reason: JobSkip


@dataclass(frozen=True, slots=True)
class JobPlan:
    selected: tuple[Job, ...]
    skipped: tuple[SkippedJob, ...]


def select_jobs(
    jobs: Sequence[Job],
    now_utc: datetime,
    *,
    budgets: Mapping[str, JobBudget],
) -> JobPlan:
    """Tarefas vencidas dentro do orçamento de cada fonte, por ordem ``(prioridade, nunca
    feita, mais atrasada, fonte, chave)``. Uma falha mais recente do que o último sucesso põe a
    tarefa em recuo durante ``failure_backoff``. Fonte sem orçamento: erro de configuração."""
    now = ensure_utc(now_utc, field="now_utc")
    keys = [(j.source, j.key) for j in jobs]
    if len(set(keys)) != len(keys):
        raise ValueError("tarefas repetidas (source, key)")
    missing = sorted({j.source for j in jobs} - set(budgets))
    if missing:
        raise ConfigurationError(f"fontes sem orçamento: {missing}")
    skipped: list[SkippedJob] = []
    due: list[tuple[tuple[int, int, float, str, str], Job]] = []
    for job in jobs:
        last_ok = None if job.last_success_utc is None else ensure_utc(job.last_success_utc)
        last_ko = None if job.last_failure_utc is None else ensure_utc(job.last_failure_utc)
        if (
            last_ko is not None
            and (last_ok is None or last_ko > last_ok)
            and timedelta(0) <= now - last_ko < job.failure_backoff
        ):
            skipped.append(SkippedJob(job, JobSkip.BACKOFF))
            continue
        if last_ok is None:
            never, overdue = 0, math.inf
        else:
            age = now - last_ok
            if timedelta(0) <= age < job.ttl:
                skipped.append(SkippedJob(job, JobSkip.FRESH))
                continue
            never, overdue = 1, (age - job.ttl).total_seconds()
        due.append(((job.priority, never, -overdue, job.source, job.key), job))
    due.sort(key=lambda item: item[0])
    remaining = {name: b.remaining for name, b in budgets.items()}
    selected: list[Job] = []
    for _, job in due:
        usable = remaining[job.source]
        if not job.high_priority:
            usable -= budgets[job.source].reserve_high_priority
        if job.cost > usable:
            skipped.append(SkippedJob(job, JobSkip.BUDGET))
            continue
        remaining[job.source] -= job.cost
        selected.append(job)
    return JobPlan(selected=tuple(selected), skipped=tuple(skipped))
