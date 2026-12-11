"""TTL dinâmico por distância ao kickoff (função pura).

``τ = kickoff_utc − now_utc``:

=====================  ==============  ============  ==========
Faixa                  Condição        TTL           Prioridade
=====================  ==============  ============  ==========
``LONG``               τ > 24 h        ``long``      3
``INTERMEDIATE``       6 h < τ ≤ 24 h  ``mid``       2
``SHORT``              τ ≤ 6 h         ``short``     1
``LINEUP``             τ ≤ janela      ``lineup``    0 (máxima)
``FROZEN``             τ ≤ 0           sem recolha   —
=====================  ==============  ============  ==========

A janela de onzes (``lineup_window``) fica dentro das últimas 6 h e tem o TTL mais curto.
Os valores por omissão são escolhas de política deste sistema, não limites de fontes.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum

from evquant.core_contracts.errors import ConfigurationError
from evquant.core_contracts.timeutils import ensure_utc

HIGH_PRIORITY_MAX = 1  # prioridades 0 (LINEUP) e 1 (SHORT) contam como alta prioridade


class TtlBand(StrEnum):
    LONG = "long"
    INTERMEDIATE = "intermediate"
    SHORT = "short"
    LINEUP = "lineup"
    FROZEN = "frozen"


@dataclass(frozen=True, slots=True)
class TtlConfig:
    long_ttl: timedelta = timedelta(hours=6)
    mid_ttl: timedelta = timedelta(hours=1)
    short_ttl: timedelta = timedelta(minutes=15)
    lineup_ttl: timedelta = timedelta(minutes=5)
    long_horizon: timedelta = timedelta(hours=24)
    short_horizon: timedelta = timedelta(hours=6)
    lineup_window: timedelta = timedelta(minutes=75)

    def __post_init__(self) -> None:
        zero = timedelta(0)
        if not zero < self.lineup_ttl <= self.short_ttl <= self.mid_ttl <= self.long_ttl:
            raise ConfigurationError("exige 0 < lineup_ttl <= short_ttl <= mid_ttl <= long_ttl")
        if not zero < self.lineup_window <= self.short_horizon < self.long_horizon:
            raise ConfigurationError("exige 0 < lineup_window <= short_horizon < long_horizon")


@dataclass(frozen=True, slots=True)
class TtlDecision:
    band: TtlBand
    ttl: timedelta | None
    priority: int | None

    @property
    def high_priority(self) -> bool:
        return self.priority is not None and self.priority <= HIGH_PRIORITY_MAX


def ttl_for(kickoff_utc: datetime, now_utc: datetime, config: TtlConfig) -> TtlDecision:
    """Faixa, TTL e prioridade de recolha para um jogo com este kickoff."""
    tau = ensure_utc(kickoff_utc, field="kickoff_utc") - ensure_utc(now_utc, field="now_utc")
    if tau <= timedelta(0):
        return TtlDecision(TtlBand.FROZEN, None, None)
    if tau <= config.lineup_window:
        return TtlDecision(TtlBand.LINEUP, config.lineup_ttl, 0)
    if tau <= config.short_horizon:
        return TtlDecision(TtlBand.SHORT, config.short_ttl, 1)
    if tau <= config.long_horizon:
        return TtlDecision(TtlBand.INTERMEDIATE, config.mid_ttl, 2)
    return TtlDecision(TtlBand.LONG, config.long_ttl, 3)


def is_fresh(last_fetched_at_utc: datetime | None, now_utc: datetime, ttl: timedelta) -> bool:
    """A última recolha ainda está dentro do TTL?"""
    if last_fetched_at_utc is None:
        return False
    age = ensure_utc(now_utc, field="now_utc") - ensure_utc(last_fetched_at_utc, field="last")
    return timedelta(0) <= age < ttl
