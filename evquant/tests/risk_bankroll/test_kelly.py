from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import pytest
from scipy import optimize

from evquant.core_contracts.errors import (
    InvalidOddsError,
    InvalidPortfolioError,
    InvalidProbabilityError,
    InvalidRiskConfigError,
)
from evquant.risk_bankroll.kelly import (
    BetCandidate,
    KellyConfig,
    StakeAdjustment,
    StakeDecision,
    correlation_factor,
    expected_value,
    full_kelly,
    size_stakes,
)

SEED = 20_261_210
TOL = 1e-12
NO_CAPS = KellyConfig(
    alpha=1.0, max_stake_pct=1.0, max_event_pct=1.0, max_round_pct=1.0,
    rho_event=0.0, rho_round=0.0, rho_direction=0.0,
)  # fmt: skip


def bet(
    bet_id: str,
    p: float,
    o: float,
    event: str | None = None,
    round_id: str = "R1",
    direction: str | None = None,
) -> BetCandidate:
    return BetCandidate(bet_id, event or f"E-{bet_id}", round_id, p, o, direction)


def by_id(decisions: tuple[StakeDecision, ...]) -> dict[str, StakeDecision]:
    return {d.bet_id: d for d in decisions}


# --------------------------------------------------------------------- Kelly completo


def test_full_kelly_known_values() -> None:
    np.testing.assert_allclose(full_kelly(0.5, 2.1), [0.05 / 1.1], rtol=1e-15)
    np.testing.assert_allclose(full_kelly(0.6, 3.0), [0.4], rtol=1e-15)
    np.testing.assert_array_equal(full_kelly([0.5, 0.4], [2.0, 2.0]), [0.0, 0.0])


def test_full_kelly_equals_ev_over_b_and_bounded_by_p() -> None:
    rng = np.random.default_rng(SEED)
    p = rng.uniform(0.01, 0.99, 5_000)
    o = 1.0 + rng.exponential(2.0, 5_000) + 1e-9
    f = full_kelly(p, o)
    ev = expected_value(p, o)
    np.testing.assert_allclose(f, np.maximum(ev / (o - 1.0), 0.0), rtol=1e-9, atol=1e-15)
    assert np.all(f >= 0.0)
    assert np.all(f <= p)
    assert np.all((f > 0.0) == (ev > 0.0))


def test_full_kelly_maximises_expected_log_growth() -> None:
    rng = np.random.default_rng(SEED)
    checked = 0
    while checked < 50:
        p = float(rng.uniform(0.05, 0.95))
        o = float(1.0 + rng.uniform(0.05, 6.0))
        if p * o - 1.0 <= 0.01:
            continue
        b = o - 1.0

        def neg_growth(f: float, p: float = p, b: float = b) -> float:
            return -(p * math.log1p(b * f) + (1.0 - p) * math.log1p(-f))

        opt = optimize.minimize_scalar(
            neg_growth, bounds=(0.0, 0.999), method="bounded", options={"xatol": 1e-12}
        )
        assert float(opt.x) == pytest.approx(float(full_kelly(p, o)[0]), abs=1e-6)
        checked += 1


def test_full_kelly_monotone_in_p() -> None:
    p = np.linspace(0.01, 0.99, 500)
    f = full_kelly(p, np.full_like(p, 2.5))
    assert np.all(np.diff(f) >= 0.0)


@pytest.mark.parametrize("p", [0.0, 1.0, -0.1, 1.1, math.nan, math.inf])
def test_full_kelly_rejects_bad_probability(p: float) -> None:
    with pytest.raises(InvalidProbabilityError):
        full_kelly(p, 2.0)


@pytest.mark.parametrize("o", [1.0, 0.5, -3.0, math.nan, math.inf])
def test_full_kelly_rejects_bad_odds(o: float) -> None:
    with pytest.raises(InvalidOddsError):
        full_kelly(0.5, o)


def test_full_kelly_rejects_shape_mismatch() -> None:
    with pytest.raises(InvalidPortfolioError):
        full_kelly([0.5, 0.6], [2.0])


# ------------------------------------------------------------------- correlação


def test_correlation_factor_formula() -> None:
    assert correlation_factor(1, 0.9) == 1.0
    assert correlation_factor(3, 0.5) == pytest.approx(0.5)
    assert correlation_factor(5, 0.0) == 1.0
    assert correlation_factor(4, 1.0) == pytest.approx(0.25)
    with pytest.raises(InvalidPortfolioError):
        correlation_factor(0, 0.5)
    with pytest.raises(InvalidRiskConfigError):
        correlation_factor(2, 1.5)


def test_same_event_correlation_reduction() -> None:
    cfg = KellyConfig(
        alpha=1.0, max_stake_pct=1.0, max_event_pct=1.0, max_round_pct=1.0,
        rho_event=0.5, rho_round=0.0, rho_direction=0.0,
    )  # fmt: skip
    out = by_id(size_stakes([bet("a", 0.55, 2.0, "E1"), bet("b", 0.30, 4.0, "E1")], cfg))
    for d in out.values():
        assert d.correlation_factor == pytest.approx(1.0 / 1.5)
        assert d.stake_pct == pytest.approx(d.kelly_fractional / 1.5)
        assert StakeAdjustment.CORRELATION_REDUCED in d.adjustments


def test_inactive_bets_do_not_count_for_correlation() -> None:
    cfg = KellyConfig(
        alpha=1.0, max_stake_pct=1.0, max_event_pct=1.0, max_round_pct=1.0,
        rho_event=0.5, rho_round=0.0, rho_direction=0.0,
    )  # fmt: skip
    out = by_id(size_stakes([bet("a", 0.55, 2.0, "E1"), bet("b", 0.20, 4.0, "E1")], cfg))
    assert out["a"].correlation_factor == 1.0
    assert out["b"].stake_pct == 0.0
    assert out["b"].adjustments == {StakeAdjustment.NO_EDGE}


def test_direction_groups_only_affect_tagged_bets() -> None:
    cfg = KellyConfig(
        alpha=1.0, max_stake_pct=1.0, max_event_pct=1.0, max_round_pct=1.0,
        rho_event=0.0, rho_round=0.0, rho_direction=0.2,
    )  # fmt: skip
    cands = [bet(f"o{i}", 0.55, 2.0, direction="OVER@R1") for i in range(3)]
    cands.append(bet("solo", 0.55, 2.0))
    out = by_id(size_stakes(cands, cfg))
    for i in range(3):
        assert out[f"o{i}"].correlation_factor == pytest.approx(1.0 / 1.4)
    assert out["solo"].correlation_factor == 1.0


def test_most_restrictive_scope_wins_not_product() -> None:
    cfg = KellyConfig(
        alpha=1.0, max_stake_pct=1.0, max_event_pct=1.0, max_round_pct=1.0,
        rho_event=0.5, rho_round=0.1, rho_direction=0.0,
    )  # fmt: skip
    cands = [bet("a", 0.55, 2.0, "E1"), bet("b", 0.55, 2.0, "E1"), bet("c", 0.55, 2.0, "E2")]
    out = by_id(size_stakes(cands, cfg))
    # a, b: evento 1/(1+0.5) = 0.667 vs jornada 1/(1+2·0.1) = 0.833 -> 0.667
    assert out["a"].correlation_factor == pytest.approx(1.0 / 1.5)
    assert out["c"].correlation_factor == pytest.approx(1.0 / 1.2)


# ------------------------------------------------------------------------ tetos


def test_single_bet_below_caps_is_exact_fractional_kelly() -> None:
    (d,) = size_stakes([bet("a", 0.52, 2.0)], KellyConfig())
    assert d.kelly_full == pytest.approx(0.04)
    assert d.stake_pct == pytest.approx(0.25 * 0.04)
    assert d.correlation_factor == 1.0
    assert d.adjustments == frozenset()


def test_bet_cap() -> None:
    (d,) = size_stakes([bet("a", 0.6, 3.0)], KellyConfig())
    assert d.kelly_fractional == pytest.approx(0.1)
    assert d.stake_pct == 0.02
    assert d.adjustments == {StakeAdjustment.CAPPED_BET}


def test_event_cap_scales_proportionally() -> None:
    cands = [bet(x, 0.6, 3.0, "E1") for x in "abc"]
    out = size_stakes(cands, KellyConfig())
    assert sum(d.stake_pct for d in out) == pytest.approx(0.03, abs=TOL)
    for d in out:
        assert d.stake_pct == pytest.approx(0.01)
        assert {StakeAdjustment.CAPPED_BET, StakeAdjustment.CAPPED_EVENT} <= d.adjustments


def test_round_cap_scales_proportionally() -> None:
    cfg = KellyConfig(rho_round=0.0)
    cands = [bet(f"b{i}", 0.6, 3.0, f"E{i}") for i in range(8)]
    out = size_stakes(cands, cfg)
    assert sum(d.stake_pct for d in out) == pytest.approx(0.10, abs=TOL)
    assert all(StakeAdjustment.CAPPED_ROUND in d.adjustments for d in out)


def test_random_portfolio_invariants() -> None:
    rng = np.random.default_rng(SEED)
    cfg = KellyConfig()
    for trial in range(200):
        n = int(rng.integers(1, 40))
        cands = [
            BetCandidate(
                bet_id=f"t{trial}-{i}",
                event_id=f"E{rng.integers(0, 6)}",
                round_id=f"R{rng.integers(0, 2)}",
                p_model=float(rng.uniform(0.05, 0.9)),
                odds_exec=float(1.05 + rng.exponential(1.5)),
                direction_key=None if rng.random() < 0.5 else f"D{rng.integers(0, 3)}",
            )
            for i in range(n)
        ]
        out = size_stakes(cands, cfg)
        assert [d.bet_id for d in out] == [c.bet_id for c in cands]
        ev_sum: defaultdict[str, float] = defaultdict(float)
        rd_sum: defaultdict[str, float] = defaultdict(float)
        for c, d in zip(cands, out, strict=True):
            assert 0.0 <= d.stake_pct <= d.kelly_fractional + TOL
            assert d.stake_pct <= cfg.max_stake_pct + TOL
            assert 0.0 < d.correlation_factor <= 1.0
            if d.expected_value <= 0.0:
                assert d.stake_pct == 0.0
                assert StakeAdjustment.NO_EDGE in d.adjustments
            ev_sum[c.event_id] += d.stake_pct
            rd_sum[c.round_id] += d.stake_pct
        assert max(ev_sum.values()) <= cfg.max_event_pct + TOL
        assert max(rd_sum.values()) <= cfg.max_round_pct + TOL


def test_permutation_equivariance_and_determinism() -> None:
    rng = np.random.default_rng(SEED)
    cands = [
        bet(f"b{i}", float(rng.uniform(0.3, 0.7)), float(rng.uniform(1.6, 3.5)), f"E{i % 4}",
            direction=f"D{i % 3}")
        for i in range(25)
    ]  # fmt: skip
    base = by_id(size_stakes(cands, KellyConfig()))
    perm = [cands[i] for i in rng.permutation(len(cands))]
    shuffled = by_id(size_stakes(perm, KellyConfig()))
    assert base == shuffled
    assert size_stakes(cands, KellyConfig()) == size_stakes(cands, KellyConfig())


def test_empty_portfolio() -> None:
    assert size_stakes([], KellyConfig()) == ()


def test_duplicate_bet_id_rejected() -> None:
    with pytest.raises(InvalidPortfolioError, match="duplicado"):
        size_stakes([bet("a", 0.5, 2.1), bet("a", 0.5, 2.1)], KellyConfig())


def test_no_caps_config_reproduces_full_kelly() -> None:
    (d,) = size_stakes([bet("a", 0.5, 2.1)], NO_CAPS)
    assert d.stake_pct == pytest.approx(0.05 / 1.1)


# ---------------------------------------------------------------- validação fail-closed


@pytest.mark.parametrize(
    "kwargs",
    [
        {"alpha": 0.0},
        {"alpha": 1.5},
        {"alpha": math.nan},
        {"max_stake_pct": 2.0},  # "2 %" escrito como percentagem
        {"max_stake_pct": 0.05},  # > max_event_pct
        {"max_round_pct": 1.5},
        {"max_stake_pct": 0.0},
        {"rho_event": -0.1},
        {"rho_round": 1.1},
        {"rho_direction": math.inf},
        {"alpha": True},
    ],
)
def test_invalid_config_fail_closed(kwargs: dict[str, float]) -> None:
    with pytest.raises(InvalidRiskConfigError):
        KellyConfig(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "exc"),
    [
        ({"bet_id": ""}, InvalidPortfolioError),
        ({"event_id": ""}, InvalidPortfolioError),
        ({"round_id": ""}, InvalidPortfolioError),
        ({"direction_key": ""}, InvalidPortfolioError),
        ({"p_model": 1.0}, InvalidProbabilityError),
        ({"p_model": math.nan}, InvalidProbabilityError),
        ({"odds_exec": 1.0}, InvalidOddsError),
        ({"odds_exec": math.inf}, InvalidOddsError),
    ],
)
def test_invalid_candidate_fail_closed(kwargs: dict[str, object], exc: type[Exception]) -> None:
    base: dict[str, object] = {
        "bet_id": "a", "event_id": "E", "round_id": "R", "p_model": 0.5, "odds_exec": 2.1,
    }  # fmt: skip
    base.update(kwargs)
    with pytest.raises(exc):
        BetCandidate(**base)  # type: ignore[arg-type]
