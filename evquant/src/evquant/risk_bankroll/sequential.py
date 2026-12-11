"""Dimensionamento sequencial de UMA aposta nova face às já abertas — paridade bit-a-bit com
``sizeNewBet`` de ``app/quant.js``.

Diferença face a :func:`evquant.risk_bankroll.kelly.size_stakes` (carteira simultânea): as
apostas abertas já estão colocadas e as suas stakes são fixas. Por isso os tetos de evento e
de jornada limitam a nova aposta ao espaço que sobra, em vez de reescalarem as anteriores.

Pipeline (frações da banca atual; 0.02 = 2 %):
  1. EV = p·o − 1;  f* = max(0, p − (1 − p)/b), b = o − 1;  f_frac = α·f*
  2. se f_frac <= 0: stake 0 (``NO_EDGE``)
  3. c = min_s 1/(1 + (n_s − 1)·ρ_s), n_s = abertas do mesmo grupo + esta,
     s ∈ {evento, jornada, direção (só se a nova tiver direção)}
  4. stake = min(f_frac·c, teto por aposta)
  5. stake = min(stake, max(0, teto evento − Σ abertas do evento))
  6. stake = min(stake, max(0, teto jornada − Σ abertas da jornada))

Paridade bit-a-bit: cada operação em vírgula flutuante é feita pela mesma ordem que no JS
(somas sequenciais pela ordem de ``open_positions``, nunca ``math.fsum`` nem numpy); as
fixtures geradas por ``app/make_fixtures.py`` são comparadas com ``Object.is`` em
``app/quant.test.mjs``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from evquant.core_contracts.errors import InvalidPortfolioError, InvalidRiskConfigError
from evquant.risk_bankroll.kelly import BetCandidate, KellyConfig, StakeAdjustment


@dataclass(frozen=True, slots=True)
class OpenPosition:
    """Aposta já colocada e ainda por liquidar (stake em fração da banca atual)."""

    event_id: str
    round_id: str
    stake_pct: float
    direction_key: str | None = None

    def __post_init__(self) -> None:
        for name, value in (("event_id", self.event_id), ("round_id", self.round_id)):
            if not isinstance(value, str) or not value:
                raise InvalidPortfolioError(f"{name} tem de ser str não vazia, recebido {value!r}")
        if self.direction_key is not None and (
            not isinstance(self.direction_key, str) or not self.direction_key
        ):
            raise InvalidPortfolioError(
                f"direction_key tem de ser None ou str não vazia, recebido {self.direction_key!r}"
            )
        stake = self.stake_pct
        if (
            isinstance(stake, bool)
            or not isinstance(stake, int | float)
            or not math.isfinite(stake)
            or not 0.0 <= stake <= 1.0
        ):
            raise InvalidPortfolioError(f"stake_pct tem de estar em [0, 1], recebido {stake!r}")


@dataclass(frozen=True, slots=True)
class SequentialDecision:
    """Resultado de :func:`size_new_bet`. ``adjustments`` mantém a ordem de aplicação."""

    expected_value: float
    kelly_full: float
    kelly_fractional: float
    correlation_factor: float
    stake_pct: float
    adjustments: tuple[StakeAdjustment, ...]
    used_event_pct: float
    used_round_pct: float


def size_new_bet(
    candidate: BetCandidate,
    open_positions: Sequence[OpenPosition],
    config: KellyConfig,
) -> SequentialDecision:
    """Stake da aposta nova (fração da banca), sem tocar nas abertas."""
    p = float(candidate.p_model)
    o = float(candidate.odds_exec)
    ev = p * o - 1.0
    b = o - 1.0
    raw_kelly = p - (1.0 - p) / b
    kelly = raw_kelly if raw_kelly > 0.0 else 0.0
    return apply_risk_limits(ev, kelly, candidate, open_positions, config)


def apply_risk_limits(
    ev: float,
    kelly: float,
    candidate: BetCandidate,
    open_positions: Sequence[OpenPosition],
    config: KellyConfig,
) -> SequentialDecision:
    """Passos 2–6 do pipeline a partir de ``EV`` e do Kelly completo ``f*`` (partilhado pelo
    Kelly binário e pelo Kelly sobre a distribuição de liquidação)."""
    fractional = config.alpha * kelly

    same_event = [x for x in open_positions if x.event_id == candidate.event_id]
    same_round = [x for x in open_positions if x.round_id == candidate.round_id]
    direction = candidate.direction_key
    same_direction = (
        [x for x in open_positions if x.direction_key == direction] if direction is not None else []
    )
    used_event = _sequential_sum([x.stake_pct for x in same_event])
    used_round = _sequential_sum([x.stake_pct for x in same_round])

    if fractional <= 0.0:
        return SequentialDecision(
            expected_value=ev,
            kelly_full=kelly,
            kelly_fractional=0.0,
            correlation_factor=1.0,
            stake_pct=0.0,
            adjustments=(StakeAdjustment.NO_EDGE,),
            used_event_pct=used_event,
            used_round_pct=used_round,
        )

    corr = min(
        _correlation(len(same_event) + 1, config.rho_event),
        _correlation(len(same_round) + 1, config.rho_round),
        _correlation(len(same_direction) + 1, config.rho_direction)
        if direction is not None
        else 1.0,
    )
    adjustments: list[StakeAdjustment] = []
    if corr < 1.0:
        adjustments.append(StakeAdjustment.CORRELATION_REDUCED)
    stake = fractional * corr
    if stake > config.max_stake_pct:
        stake = config.max_stake_pct
        adjustments.append(StakeAdjustment.CAPPED_BET)
    room_event = _non_negative(config.max_event_pct - used_event)
    if stake > room_event:
        stake = room_event
        adjustments.append(StakeAdjustment.CAPPED_EVENT)
    room_round = _non_negative(config.max_round_pct - used_round)
    if stake > room_round:
        stake = room_round
        adjustments.append(StakeAdjustment.CAPPED_ROUND)
    return SequentialDecision(
        expected_value=ev,
        kelly_full=kelly,
        kelly_fractional=fractional,
        correlation_factor=corr,
        stake_pct=stake,
        adjustments=tuple(adjustments),
        used_event_pct=used_event,
        used_round_pct=used_round,
    )


def validate_min_ev(min_ev: float) -> float:
    """EV mínimo em [0, 1) (fração: 0.02 = 2 %)."""
    if (
        isinstance(min_ev, bool)
        or not isinstance(min_ev, int | float)
        or not math.isfinite(min_ev)
        or not 0.0 <= min_ev < 1.0
    ):
        raise InvalidRiskConfigError(f"min_ev tem de estar em [0, 1), recebido {min_ev!r}")
    return float(min_ev)


def min_value_odds(p_used: float, min_ev: float) -> float:
    """Odd mínima com valor: o EV da odd ``o`` é p·o − 1 >= EV mín. ⇔ o >= (1 + EV mín.)/p."""
    if (
        isinstance(p_used, bool)
        or not isinstance(p_used, int | float)
        or not math.isfinite(p_used)
        or not 0.0 < p_used < 1.0
    ):
        raise InvalidRiskConfigError(f"p_used tem de estar em (0, 1), recebido {p_used!r}")
    return (1.0 + validate_min_ev(min_ev)) / float(p_used)


def final_stake(decision: SequentialDecision, min_ev: float) -> float:
    """Stake a colocar: 0 se o EV ficar abaixo do mínimo (``finalStake`` no JS)."""
    return 0.0 if decision.expected_value < validate_min_ev(min_ev) else decision.stake_pct


# --------------------------------------------------------------------------- internos


def _sequential_sum(values: Sequence[float]) -> float:
    """Soma pela ordem dada (igual a ``let s = 0; for (x of a) s += x`` no JS)."""
    total = 0.0
    for value in values:
        total += value
    return total


def _correlation(n_correlated: int, rho: float) -> float:
    return 1.0 / (1.0 + max(n_correlated - 1, 0) * rho)


def _non_negative(value: float) -> float:
    """``Math.max(0, x)`` para x finito (devolve +0.0 quando x <= 0)."""
    return value if value > 0.0 else 0.0
