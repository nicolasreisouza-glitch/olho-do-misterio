"""Blend modelo/mercado: peso w(τ, frescura, OOS), pool logarítmico e causalidade do OOS."""

from __future__ import annotations

import dataclasses
import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from evquant.core_contracts.errors import CausalityViolationError, InvalidProbabilityError
from evquant.core_contracts.quality import QualityFlag
from evquant.modeling_calibration import market_blend as mb

T0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)
KICKOFF = T0 + timedelta(days=200)
DECISION = KICKOFF - timedelta(hours=20)


def observation(
    i: int, outcome: int, model: tuple[float, ...], market: tuple[float, ...]
) -> mb.OosObservation:
    kickoff = T0 + timedelta(days=i % 150, hours=i % 7)
    return mb.OosObservation(
        match_id=f"o{i}",
        kickoff_utc=kickoff,
        predicted_at_utc=kickoff - timedelta(hours=1),
        result_effective_ts_utc=kickoff + timedelta(hours=3),
        p_model=model,
        p_market=market,
        outcome=outcome,
    )


def history(n: int, *, model_better: bool, seed: int = 5) -> list[mb.OosObservation]:
    """Resultados gerados pela verdade; o lado "melhor" prevê a verdade, o outro é ruidoso."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        truth = rng.dirichlet([6.0, 3.0, 4.0])
        noisy = rng.dirichlet(30.0 * truth)
        outcome = int(rng.choice(3, p=truth))
        good, bad = tuple(float(x) for x in truth), tuple(float(x) for x in noisy)
        out.append(
            observation(i, outcome, good if model_better else bad, bad if model_better else good)
        )
    return out


def weight(oos: mb.OosPerformance | None, **kwargs: object) -> mb.BlendWeight:
    params: dict[str, object] = {
        "kickoff_utc": KICKOFF,
        "t_decision_utc": DECISION,
        "model_info_ts_utc": DECISION - timedelta(days=2),
        "market_effective_ts_utc": DECISION - timedelta(hours=1),
        "oos": oos,
    }
    params.update(kwargs)
    return mb.blend_weight(**params)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- OOS


def test_oos_log_loss_and_delta() -> None:
    rows = [observation(0, 0, (0.5, 0.3, 0.2), (0.4, 0.3, 0.3))]
    perf = mb.oos_performance(rows, t_decision_utc=KICKOFF)
    assert perf.n == 1
    assert perf.model_log_loss == pytest.approx(-math.log(0.5))
    assert perf.market_log_loss == pytest.approx(-math.log(0.4))
    assert perf.delta == pytest.approx(math.log(0.5) - math.log(0.4))
    empty = mb.oos_performance([], t_decision_utc=KICKOFF)
    assert (empty.n, empty.delta, empty.model_log_loss) == (0, 0.0, None)


def test_oos_only_counts_results_known_at_decision() -> None:
    rows = history(120, model_better=True)
    cut = rows[60].result_effective_ts_utc
    perf = mb.oos_performance(rows, t_decision_utc=cut)
    known = [r for r in rows if r.result_effective_ts_utc <= cut]
    assert perf.n == len(known)
    assert perf.future_excluded == len(rows) - len(known)
    # Adversário: resultados futuros com probabilidade quase zero no modelo não pesam nada.
    poison = [
        dataclasses.replace(
            observation(1000 + i, 2, (0.98, 0.01, 0.01), (0.2, 0.2, 0.6)),
            kickoff_utc=cut + timedelta(hours=1),
            predicted_at_utc=cut,
            result_effective_ts_utc=cut + timedelta(days=1),
        )
        for i in range(50)
    ]
    same = mb.oos_performance([*rows, *poison], t_decision_utc=cut)
    assert (same.n, same.model_log_loss) == (perf.n, perf.model_log_loss)


def test_oos_window_and_duplicates() -> None:
    rows = history(100, model_better=False)
    end = max(r.result_effective_ts_utc for r in rows)
    recent = mb.oos_performance(rows, t_decision_utc=end, window=timedelta(days=30))
    assert 0 < recent.n < len(rows)
    with pytest.raises(ValueError, match="repetido"):
        mb.oos_performance([rows[0], rows[0]], t_decision_utc=end)
    with pytest.raises(ValueError, match="window"):
        mb.oos_performance(rows, t_decision_utc=end, window=timedelta(0))


def test_observation_contract() -> None:
    with pytest.raises(CausalityViolationError):
        mb.OosObservation(
            "x", KICKOFF, KICKOFF, KICKOFF + timedelta(hours=3), (0.5, 0.5), (0.5, 0.5), 0
        )
    with pytest.raises(CausalityViolationError):
        mb.OosObservation("x", KICKOFF, DECISION, KICKOFF, (0.5, 0.5), (0.5, 0.5), 0)
    with pytest.raises(InvalidProbabilityError):
        mb.OosObservation(
            "x", KICKOFF, DECISION, KICKOFF + timedelta(hours=3), (0.6, 0.5), (0.5, 0.5), 0
        )
    with pytest.raises(InvalidProbabilityError):
        mb.OosObservation(
            "x", KICKOFF, DECISION, KICKOFF + timedelta(hours=3), (0.5, 0.5), (0.2, 0.3, 0.5), 0
        )
    with pytest.raises(ValueError, match="fora"):
        mb.OosObservation(
            "x", KICKOFF, DECISION, KICKOFF + timedelta(hours=3), (0.5, 0.5), (0.5, 0.5), 2
        )
    with pytest.raises(ValueError, match="fora"):
        mb.OosObservation(
            "x", KICKOFF, DECISION, KICKOFF + timedelta(hours=3), (0.5, 0.5), (0.5, 0.5), True
        )


# --------------------------------------------------------------------------- peso


def test_no_evidence_means_market_only() -> None:
    w = weight(None)
    assert w.weight == 0.0
    assert set(w.flags) == {QualityFlag.BLEND_MARKET_ONLY, QualityFlag.OOS_INSUFFICIENT}
    w_empty = weight(mb.oos_performance([], t_decision_utc=DECISION))
    assert w_empty.weight == 0.0


def test_better_model_earns_more_weight_than_worse_model() -> None:
    good = mb.oos_performance(history(400, model_better=True), t_decision_utc=DECISION)
    bad = mb.oos_performance(history(400, model_better=False), t_decision_utc=DECISION)
    assert good.delta > 0 > bad.delta
    w_good, w_bad = weight(good), weight(bad)
    assert w_good.weight > w_bad.weight > 0.0
    assert w_good.flags == ()
    assert w_good.oos_matches == 400


def test_weight_components_follow_the_formula() -> None:
    cfg = mb.BlendConfig()
    perf = mb.oos_performance(history(300, model_better=True), t_decision_utc=DECISION)
    w = weight(perf, config=cfg)
    skill = (
        300
        / (300 + cfg.oos_prior_matches)
        * min(cfg.oos_skill_cap, math.exp(cfg.oos_skill_scale * perf.delta))
    )
    model_fresh = 0.5 ** (2.0 / cfg.model_half_life_days)
    market_fresh = 0.5 ** (1.0 / cfg.market_half_life_hours)
    tau = 1 + cfg.market_sharpening * math.exp(-20.0 / cfg.tau_scale_hours)
    raw = skill * model_fresh / (skill * model_fresh + tau * market_fresh)
    assert w.oos_skill == pytest.approx(skill, rel=1e-12)
    assert w.model_freshness == pytest.approx(model_fresh, rel=1e-12)
    assert w.market_freshness == pytest.approx(market_fresh, rel=1e-12)
    assert w.tau_factor == pytest.approx(tau, rel=1e-12)
    assert w.tau_hours == pytest.approx(20.0)
    assert w.raw_weight == pytest.approx(raw, rel=1e-12)
    assert w.weight == pytest.approx(min(cfg.max_model_weight, raw), rel=1e-12)


def test_market_gains_weight_close_to_kickoff_and_stale_inputs_lose_it() -> None:
    early = KICKOFF - timedelta(days=4)
    perf = mb.oos_performance(history(400, model_better=True), t_decision_utc=early)

    def at(t_dec: datetime) -> mb.BlendWeight:  # mesmas idades: só τ muda
        return weight(
            perf,
            t_decision_utc=t_dec,
            model_info_ts_utc=t_dec - timedelta(days=2),
            market_effective_ts_utc=t_dec - timedelta(hours=1),
        )

    far, near = at(KICKOFF - timedelta(days=3)), at(KICKOFF - timedelta(minutes=30))
    assert near.tau_factor > far.tau_factor
    assert near.weight < far.weight
    old_model = weight(perf, model_info_ts_utc=DECISION - timedelta(days=30))
    old_quote = weight(perf, market_effective_ts_utc=DECISION - timedelta(days=2))
    base = weight(perf)
    assert old_model.weight < base.weight < old_quote.weight


def test_weight_is_capped_and_unreliable_models_are_silenced() -> None:
    perf = mb.oos_performance(history(5000, model_better=True), t_decision_utc=DECISION)
    capped = weight(perf, config=mb.BlendConfig(max_model_weight=0.2, market_precision=0.01))
    assert capped.weight == 0.2
    assert capped.raw_weight > 0.2
    for flag in (QualityFlag.MODEL_FALLBACK_PRIOR, QualityFlag.INSUFFICIENT_HISTORY):
        silenced = weight(perf, model_flags=(flag,))
        assert silenced.weight == 0.0
        assert QualityFlag.BLEND_MARKET_ONLY in silenced.flags


def test_few_oos_matches_are_flagged() -> None:
    perf = mb.oos_performance(history(10, model_better=True), t_decision_utc=DECISION)
    w = weight(perf)
    assert QualityFlag.OOS_INSUFFICIENT in w.flags
    assert w.weight > 0.0


def test_weight_causality() -> None:
    perf = mb.oos_performance([], t_decision_utc=DECISION)
    with pytest.raises(CausalityViolationError):
        weight(perf, t_decision_utc=KICKOFF)
    with pytest.raises(CausalityViolationError):
        weight(perf, model_info_ts_utc=DECISION + timedelta(seconds=1))
    with pytest.raises(CausalityViolationError):
        weight(perf, market_effective_ts_utc=DECISION + timedelta(seconds=1))
    future = mb.oos_performance([], t_decision_utc=DECISION + timedelta(seconds=1))
    with pytest.raises(CausalityViolationError):
        weight(future)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_model_weight": 1.5},
        {"model_precision": 0.0},
        {"tau_scale_hours": -1.0},
        {"market_sharpening": -0.1},
        {"oos_min_matches": -1},
        {"oos_skill_cap": math.inf},
    ],
)
def test_config_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match=r"tem de|fora"):
        mb.BlendConfig(**kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- pool


def test_blend_pools_in_log_space_and_keeps_audit_trail() -> None:
    perf = mb.oos_performance(history(400, model_better=True), t_decision_utc=DECISION)
    w = weight(perf)
    raw, fair = (0.5, 0.3, 0.2), (0.45, 0.28, 0.27)
    result = mb.blend_probabilities(raw, fair, w, model_flags=(QualityFlag.XG_MISSING,))
    logs = [
        w.weight * math.log(a) + (1 - w.weight) * math.log(b)
        for a, b in zip(raw, fair, strict=True)
    ]
    z = sum(math.exp(v) for v in logs)
    assert result.p_model == pytest.approx(tuple(math.exp(v) / z for v in logs), abs=1e-15)
    assert result.p_model_raw == raw
    assert result.p_market_fair == fair
    assert result.weight is w
    assert QualityFlag.XG_MISSING in result.flags
    # Duas vias: média ponderada dos logits.
    two = mb.blend_probabilities((0.6, 0.4), (0.5, 0.5), w)
    logit = w.weight * math.log(0.6 / 0.4)
    assert two.p_model[0] == pytest.approx(1 / (1 + math.exp(-logit)), abs=1e-15)


def test_zero_weight_returns_the_market_exactly() -> None:
    w = weight(None)
    fair = (0.45, 0.28, 0.27)
    result = mb.blend_probabilities((0.5, 0.3, 0.2), fair, w)
    assert result.p_model == fair
    assert QualityFlag.BLEND_MARKET_ONLY in result.flags
