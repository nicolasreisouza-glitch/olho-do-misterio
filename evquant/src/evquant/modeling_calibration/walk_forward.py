"""Validação walk-forward do Dixon-Coles contra o mercado (desempenho fora da amostra causal).

Para cada dia de jogos passado (data UTC do kickoff), o modelo é reajustado só com resultados
conhecidos antes da primeira cotação sharp desse dia (``t_fit = min(effective_ts)``) e prevê
cada jogo no instante em que a cotação existia (``predicted_at = effective_ts < kickoff``). O
resultado só conta para o desempenho depois de conhecido (``result.effective_ts_utc``), o que
:func:`evquant.modeling_calibration.market_blend.oos_performance` volta a verificar as-of.

Ajustes que caem no prior (``MODEL_FALLBACK_PRIOR``) e previsões que o blend nunca usaria
(``INSUFFICIENT_HISTORY``: peso 0) não geram observações — o desempenho mede o modelo no regime
em que ele tem voz. O ajuste anterior convergido é passado como ``previous`` (fallback
determinístico).

Sem I/O, sem relógio, sem estado global mutável.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, datetime

from evquant.core_contracts.errors import CausalityViolationError, ModelFitError
from evquant.core_contracts.schemas import MarketKey, MarketKind, MatchResult
from evquant.core_contracts.timeutils import ensure_utc
from evquant.modeling_calibration.dixon_coles import (
    DCConfig,
    DCFit,
    FitStatus,
    fit_dixon_coles,
    market_probabilities,
    predict_match,
)
from evquant.modeling_calibration.market_blend import UNRELIABLE_MODEL_FLAGS, OosObservation
from evquant.normalization_alignment.asof import filter_asof

ONE_X_TWO = MarketKey(kind=MarketKind.ONE_X_TWO)


@dataclass(frozen=True, slots=True)
class PastMarket:
    """Probabilidades justas do mercado (1X2) de um jogo passado e quando existiam."""

    match_id: str
    kickoff_utc: datetime
    effective_ts_utc: datetime
    p_market_fair: tuple[float, float, float]

    def __post_init__(self) -> None:
        if ensure_utc(self.effective_ts_utc, field="effective_ts_utc") >= ensure_utc(
            self.kickoff_utc, field="kickoff_utc"
        ):
            raise CausalityViolationError(f"{self.match_id}: cotação não anterior ao kickoff")


@dataclass(frozen=True, slots=True)
class WalkForward:
    observations: tuple[OosObservation, ...]
    fits: int
    fallbacks: int
    skipped_prior: int
    last_fit: DCFit | None


def _outcome(result: MatchResult) -> int:
    if result.home_goals > result.away_goals:
        return 0
    return 1 if result.home_goals == result.away_goals else 2


def walk_forward_oos(
    results: Sequence[MatchResult],
    markets: Sequence[PastMarket],
    *,
    t_decision_utc: datetime,
    config: DCConfig | None = None,
    adjust: Callable[[MatchResult, datetime], tuple[float, float]] | None = None,
) -> WalkForward:
    """Observações OOS (modelo vs mercado) de jogos com resultado conhecido em ``t_decision``.

    ``adjust(jogo, instante)`` devolve os multiplicadores de ``(λ, μ)`` do contexto desse jogo
    nesse instante (a mesma função pura usada no feed), para que o desempenho OOS meça o modelo
    tal como ele é usado. Tem de ser causal: só pode usar dados conhecidos no instante dado."""
    t_dec = ensure_utc(t_decision_utc, field="t_decision_utc")
    known = filter_asof(results, t_decision_utc=t_dec, effective_ts=lambda r: r.effective_ts_utc)
    by_id = {r.match_id: r for r in known.records}
    eligible = sorted(
        (m for m in markets if m.match_id in by_id and m.effective_ts_utc <= t_dec),
        key=lambda m: (m.kickoff_utc, m.match_id),
    )
    days: dict[date, list[PastMarket]] = {}
    for market in eligible:
        days.setdefault(market.kickoff_utc.date(), []).append(market)
    observations: list[OosObservation] = []
    previous: DCFit | None = None
    fits = fallbacks = skipped = 0
    for day in sorted(days):
        group = days[day]
        t_fit = min(m.effective_ts_utc for m in group)
        try:
            report = fit_dixon_coles(
                list(by_id.values()), t_decision_utc=t_fit, config=config, previous=previous
            )
        except ModelFitError:
            skipped += len(group)
            continue
        fits += 1
        fit = report.fit
        if fit.status is FitStatus.FALLBACK_PRIOR:
            skipped += len(group)
            continue
        if fit.status is FitStatus.FALLBACK_PREVIOUS:
            fallbacks += 1
        else:
            previous = fit
        for market in group:
            result = by_id[market.match_id]
            prediction = predict_match(
                fit,
                result.home_team_id,
                result.away_team_id,
                kickoff_utc=result.kickoff_utc,
                t_decision_utc=market.effective_ts_utc,
                lambda_multipliers=(1.0, 1.0)
                if adjust is None
                else adjust(result, market.effective_ts_utc),
            )
            if not UNRELIABLE_MODEL_FLAGS.isdisjoint(prediction.flags):
                skipped += 1
                continue
            probs = market_probabilities(prediction.matrix, ONE_X_TWO).probabilities
            observations.append(
                OosObservation(
                    match_id=market.match_id,
                    kickoff_utc=result.kickoff_utc,
                    predicted_at_utc=market.effective_ts_utc,
                    result_effective_ts_utc=result.effective_ts_utc,
                    p_model=probs,
                    p_market=market.p_market_fair,
                    outcome=_outcome(result),
                )
            )
    return WalkForward(tuple(observations), fits, fallbacks, skipped, previous)
