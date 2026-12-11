"""Planeador de recolhas (função pura): o que pedir agora, por que ordem, dentro do orçamento.

Para cada alvo (um pedido a uma fonte que cobre jogos com o kickoff mais próximo indicado):

1. ``ttl_for`` dá a faixa; ``FROZEN`` (jogo já começou) nunca é recolhido.
2. Se a última recolha ainda está dentro do TTL, o alvo está ``FRESH``.
3. Os restantes ordenam-se por ``(prioridade, nunca recolhido primeiro, mais atrasado primeiro,
   kickoff, fonte, request_key)`` — ordem total e determinística.
4. Seleção gulosa: fonte com circuito aberto → ``CIRCUIT_OPEN``; sem orçamento (respeitando a
   reserva de alta prioridade) → ``BUDGET``; acima de ``max_requests`` → ``BUDGET``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from evquant.core_contracts.errors import ConfigurationError
from evquant.core_contracts.timeutils import ensure_utc
from evquant.ingestion_cache.ttl_policy import TtlBand, TtlConfig, is_fresh, ttl_for


@dataclass(frozen=True, slots=True)
class FetchTarget:
    source: str
    request_key: str
    kickoff_utc: datetime
    last_fetched_at_utc: datetime | None = None
    cost: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.cost, bool) or not isinstance(self.cost, int) or self.cost < 1:
            raise ValueError(f"cost tem de ser inteiro >= 1, recebido {self.cost!r}")


@dataclass(frozen=True, slots=True)
class SourceBudget:
    """Orçamento disponível agora para uma fonte (quota restante e estado do breaker)."""

    remaining: int
    reserve_high_priority: int = 0
    breaker_allows: bool = True


class SkipReason(StrEnum):
    FROZEN = "frozen"
    FRESH = "fresh"
    CIRCUIT_OPEN = "circuit_open"
    BUDGET = "budget"


@dataclass(frozen=True, slots=True)
class PlannedFetch:
    target: FetchTarget
    band: TtlBand
    priority: int
    high_priority: bool


@dataclass(frozen=True, slots=True)
class SkippedFetch:
    target: FetchTarget
    reason: SkipReason
    band: TtlBand


@dataclass(frozen=True, slots=True)
class FetchPlan:
    selected: tuple[PlannedFetch, ...]
    skipped: tuple[SkippedFetch, ...]


def plan_fetches(
    targets: Sequence[FetchTarget],
    now_utc: datetime,
    *,
    ttl_config: TtlConfig,
    budgets: Mapping[str, SourceBudget],
    max_requests: int | None = None,
) -> FetchPlan:
    now = ensure_utc(now_utc, field="now_utc")
    if max_requests is not None and max_requests < 0:
        raise ValueError("max_requests tem de ser >= 0")
    keys = [(t.source, t.request_key) for t in targets]
    if len(set(keys)) != len(keys):
        raise ValueError("alvos repetidos (source, request_key): agrega-os num só alvo")
    missing = sorted({t.source for t in targets} - set(budgets))
    if missing:
        raise ConfigurationError(f"fontes sem orçamento: {missing}")

    skipped: list[SkippedFetch] = []
    due: list[tuple[tuple[int, int, float, datetime, str, str], PlannedFetch]] = []
    for target in targets:
        decision = ttl_for(target.kickoff_utc, now, ttl_config)
        if decision.ttl is None or decision.priority is None:
            skipped.append(SkippedFetch(target, SkipReason.FROZEN, decision.band))
            continue
        if is_fresh(target.last_fetched_at_utc, now, decision.ttl):
            skipped.append(SkippedFetch(target, SkipReason.FRESH, decision.band))
            continue
        if target.last_fetched_at_utc is None:
            never, overdue = 0, 0.0
        else:
            last = ensure_utc(target.last_fetched_at_utc, field="last_fetched_at_utc")
            never, overdue = 1, (now - (last + decision.ttl)).total_seconds()
        sort_key = (
            decision.priority,
            never,
            -overdue,
            ensure_utc(target.kickoff_utc, field="kickoff_utc"),
            target.source,
            target.request_key,
        )
        due.append(
            (
                sort_key,
                PlannedFetch(target, decision.band, decision.priority, decision.high_priority),
            )
        )

    due.sort(key=lambda item: item[0])
    remaining = {name: budget.remaining for name, budget in budgets.items()}
    selected: list[PlannedFetch] = []
    for _, planned in due:
        target = planned.target
        budget = budgets[target.source]
        if not budget.breaker_allows:
            skipped.append(SkippedFetch(target, SkipReason.CIRCUIT_OPEN, planned.band))
            continue
        usable = remaining[target.source]
        if not planned.high_priority:
            usable -= budget.reserve_high_priority
        if target.cost > usable or (max_requests is not None and len(selected) >= max_requests):
            skipped.append(SkippedFetch(target, SkipReason.BUDGET, planned.band))
            continue
        remaining[target.source] -= target.cost
        selected.append(planned)
    return FetchPlan(selected=tuple(selected), skipped=tuple(skipped))
