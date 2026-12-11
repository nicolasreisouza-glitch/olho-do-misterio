"""Kelly sobre a distribuição de liquidação (linhas de quarto): E[log], inclinação e limites."""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import optimize

from evquant.core_contracts.errors import (
    InvalidOddsError,
    InvalidProbabilityError,
    InvalidRiskConfigError,
)
from evquant.core_contracts.schemas import MarketKey, MarketKind
from evquant.modeling_calibration.dixon_coles import score_matrix
from evquant.risk_bankroll.kelly import BetCandidate, KellyConfig, StakeAdjustment
from evquant.risk_bankroll.quarter_kelly import (
    BISECTION_STEPS,
    DISTRIBUTION_SUM_TOLERANCE,
    SettlementDistribution,
    kelly_distribution,
    log_growth,
    log_growth_slope,
    selection_distribution,
    size_new_bet_distribution,
    tilt_distribution,
)
from evquant.risk_bankroll.sequential import OpenPosition, size_new_bet

SEED = 20_261_211
CFG = KellyConfig()
MATRIX = score_matrix(1.6, 1.1, -0.05)
QUARTER_LINES = (-1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25)


def ah(line: float) -> MarketKey:
    return MarketKey(kind=MarketKind.ASIAN_HANDICAP, line=line)


def binary_kelly(p: float, odds: float) -> float:
    return max(0.0, p - (1.0 - p) / (odds - 1.0))


def random_distribution(rng: np.random.Generator) -> SettlementDistribution:
    """Distribuição com zeros aleatórios (como nas linhas reais), sempre com lado perdedor."""
    weights = rng.dirichlet(np.ones(5))
    mask = rng.random(5) < 0.7
    mask[4] = True  # perdida possível: Kelly limitado
    mask[0] = True
    values = np.where(mask, weights, 0.0)
    values = values / values.sum()
    win, half_win, void, half_loss = (float(v) for v in values[:4])
    loss = 1.0 - math.fsum((win, half_win, void, half_loss))
    return SettlementDistribution(win, half_win, void, half_loss, loss)


def scipy_argmax(dist: SettlementDistribution, odds: float) -> float:
    upper = 1.0 - 1e-12 if dist.loss > 0.0 else 1.0
    found = optimize.minimize_scalar(
        lambda f: -log_growth(dist, odds, f),
        bounds=(0.0, upper),
        method="bounded",
        options={"xatol": 1e-13, "maxiter": 2000},
    )
    return float(found.x)


class TestSettlementDistribution:
    def test_shares(self) -> None:
        d = SettlementDistribution(0.4, 0.2, 0.1, 0.1, 0.2)
        assert d.winning_share == pytest.approx(0.5, abs=1e-15)
        assert d.losing_share == pytest.approx(0.25, abs=1e-15)
        assert d.no_push_probability == pytest.approx(2 / 3, abs=1e-15)
        assert d.as_tuple() == (0.4, 0.2, 0.1, 0.1, 0.2)

    @pytest.mark.parametrize(
        "values",
        [
            (0.5, 0.0, 0.0, 0.0, 0.4),
            (0.5, -0.1, 0.0, 0.0, 0.6),
            (math.nan, 0.0, 0.0, 0.0, 1.0),
            (math.inf, 0.0, 0.0, 0.0, 0.0),
            (True, 0.0, 0.0, 0.0, 0.0),
            ("0.5", 0.0, 0.0, 0.0, 0.5),
        ],
    )
    def test_rejects(self, values: tuple[object, ...]) -> None:
        with pytest.raises(InvalidRiskConfigError):
            SettlementDistribution(*values)  # type: ignore[arg-type]

    def test_sum_tolerance(self) -> None:
        SettlementDistribution(0.5, 0.0, 0.0, 0.0, 0.5 + DISTRIBUTION_SUM_TOLERANCE / 2)
        with pytest.raises(InvalidRiskConfigError, match="soma"):
            SettlementDistribution(0.5, 0.0, 0.0, 0.0, 0.5 + 2 * DISTRIBUTION_SUM_TOLERANCE)


class TestSelectionDistribution:
    def test_minus_quarter_maps_draw_to_half_loss(self) -> None:
        p = MATRIX.probabilities
        n = p.shape[0]
        home = math.fsum(float(p[i, j]) for i in range(n) for j in range(n) if i > j)
        draw = math.fsum(float(p[i, i]) for i in range(n))
        d = selection_distribution(MATRIX, ah(-0.25), 0)
        assert d.win == pytest.approx(home, abs=1e-12)
        assert d.half_loss == pytest.approx(draw, abs=1e-12)
        assert d.half_win == 0.0
        assert d.void == 0.0

    def test_minus_three_quarters_maps_one_goal_win_to_half_win(self) -> None:
        p = MATRIX.probabilities
        n = p.shape[0]
        by_one = math.fsum(float(p[i + 1, i]) for i in range(n - 1))
        d = selection_distribution(MATRIX, ah(-0.75), 0)
        assert d.half_win == pytest.approx(by_one, abs=1e-12)
        assert d.half_loss == 0.0

    @pytest.mark.parametrize("line", QUARTER_LINES)
    def test_sides_mirror(self, line: float) -> None:
        home = selection_distribution(MATRIX, ah(line), 0)
        away = selection_distribution(MATRIX, ah(line), 1)
        assert away.win == pytest.approx(home.loss, abs=1e-15)
        assert away.half_win == pytest.approx(home.half_loss, abs=1e-15)
        assert away.void == pytest.approx(home.void, abs=1e-15)

    def test_outcome_out_of_range(self) -> None:
        with pytest.raises(InvalidRiskConfigError, match="fora do mercado"):
            selection_distribution(MATRIX, ah(-0.25), 2)


class TestTilt:
    @pytest.mark.parametrize("p", [0.05, 0.3, 0.5, 0.61, 0.95])
    def test_hits_target_and_keeps_shape(self, p: float) -> None:
        d = SettlementDistribution(0.3, 0.15, 0.1, 0.2, 0.25)
        t = tilt_distribution(d, p)
        assert t.no_push_probability == pytest.approx(p, abs=1e-15)
        assert t.half_win / t.win == pytest.approx(d.half_win / d.win, rel=1e-14)
        assert t.half_loss / t.loss == pytest.approx(d.half_loss / d.loss, rel=1e-14)
        assert t.void / t.loss == pytest.approx(d.void / d.loss, rel=1e-14)

    def test_own_probability_is_identity(self) -> None:
        d = selection_distribution(MATRIX, ah(-0.75), 0)
        t = tilt_distribution(d, d.no_push_probability)
        assert t.as_tuple() == pytest.approx(d.as_tuple(), abs=1e-15)

    @pytest.mark.parametrize(
        "dist",
        [
            SettlementDistribution(0.0, 0.0, 0.5, 0.2, 0.3),
            SettlementDistribution(0.6, 0.2, 0.2, 0.0, 0.0),
        ],
    )
    def test_needs_both_sides(self, dist: SettlementDistribution) -> None:
        with pytest.raises(InvalidRiskConfigError, match="inclinável"):
            tilt_distribution(dist, 0.5)

    @pytest.mark.parametrize("p", [0.0, 1.0, -0.1, math.nan])
    def test_target_must_be_open_probability(self, p: float) -> None:
        with pytest.raises(InvalidProbabilityError):
            tilt_distribution(SettlementDistribution(0.5, 0.0, 0.0, 0.0, 0.5), p)


class TestKellyDistribution:
    def test_binary_matches_closed_form(self) -> None:
        rng = np.random.default_rng(SEED)
        for _ in range(300):
            p = float(rng.uniform(0.05, 0.95))
            odds = float(rng.uniform(1.05, 8.0))
            got = kelly_distribution(SettlementDistribution(p, 0.0, 0.0, 0.0, 1.0 - p), odds)
            assert got == pytest.approx(binary_kelly(p, odds), abs=1e-14)

    def test_push_without_halves_equals_binary_on_no_push_probability(self) -> None:
        # linha inteira (push): o Kelly binário com q = W/(W + L) já é o ótimo de E[log]
        d = SettlementDistribution(0.5, 0.0, 0.2, 0.0, 0.3)
        q = d.no_push_probability
        for odds in (1.7, 1.9, 2.4):
            assert kelly_distribution(d, odds) == pytest.approx(binary_kelly(q, odds), abs=1e-14)

    def test_no_edge_is_zero(self) -> None:
        d = SettlementDistribution(0.4, 0.1, 0.0, 0.1, 0.4)
        assert log_growth_slope(d, 1.9, 0.0) < 0.0
        assert kelly_distribution(d, 1.9) == 0.0
        assert log_growth_slope(d, 2.0, 0.0) == 0.0  # EV nulo: sem edge
        assert kelly_distribution(d, 2.0) == 0.0
        fair = SettlementDistribution(0.5, 0.0, 0.0, 0.0, 0.5)
        assert kelly_distribution(fair, 2.0) == 0.0

    def test_half_losses_only_can_hit_full_stake(self) -> None:
        d = SettlementDistribution(0.9, 0.0, 0.0, 0.1, 0.0)
        assert log_growth_slope(d, 2.0, 1.0) >= 0.0
        assert kelly_distribution(d, 2.0) == 1.0

    def test_half_losses_only_interior_root(self) -> None:
        d = SettlementDistribution(0.4, 0.0, 0.0, 0.6, 0.0)
        f = kelly_distribution(d, 2.0)
        assert 0.0 < f < 1.0
        assert f == pytest.approx(scipy_argmax(d, 2.0), abs=1e-7)

    def test_unbounded_without_losing_outcomes(self) -> None:
        with pytest.raises(InvalidRiskConfigError, match="ilimitado"):
            kelly_distribution(SettlementDistribution(0.3, 0.2, 0.5, 0.0, 0.0), 1.5)
        assert kelly_distribution(SettlementDistribution(0.0, 0.0, 1.0, 0.0, 0.0), 1.5) == 0.0

    @pytest.mark.parametrize("odds", [1.0, 0.5, math.nan, math.inf])
    def test_invalid_odds(self, odds: float) -> None:
        with pytest.raises(InvalidOddsError):
            kelly_distribution(SettlementDistribution(0.5, 0.0, 0.0, 0.0, 0.5), odds)

    def test_returns_left_end_with_positive_slope(self) -> None:
        d = SettlementDistribution(0.45, 0.2, 0.05, 0.1, 0.2)
        f = kelly_distribution(d, 2.1)
        assert log_growth_slope(d, 2.1, f) > 0.0
        assert log_growth_slope(d, 2.1, f + 1e-12) <= 0.0
        assert BISECTION_STEPS == 100

    def test_maximises_expected_log_against_scipy(self) -> None:
        rng = np.random.default_rng(SEED)
        checked = 0
        for _ in range(400):
            d = random_distribution(rng)
            odds = float(rng.uniform(1.1, 6.0))
            f = kelly_distribution(d, odds)
            if f == 0.0:
                assert log_growth_slope(d, odds, 0.0) <= 0.0
                continue
            checked += 1
            reference = scipy_argmax(d, odds)
            assert f == pytest.approx(reference, abs=1e-6)
            best = log_growth(d, odds, f)
            assert best >= log_growth(d, odds, reference) - 1e-15
            for g in np.linspace(0.0, min(f * 3, 0.999), 61):
                assert best >= log_growth(d, odds, float(g)) - 1e-15
        assert checked > 100


class TestAgainstBinaryApproximation:
    """Com meios ganhos/meias perdas, o Kelly binário com ``q`` sem push é só aproximado."""

    @pytest.mark.parametrize("line", QUARTER_LINES)
    @pytest.mark.parametrize("side", [0, 1])
    def test_distribution_kelly_has_higher_expected_log(self, line: float, side: int) -> None:
        d = selection_distribution(MATRIX, ah(line), side)
        q = d.no_push_probability
        odds = 1.06 / q  # 6 % de edge sobre o próprio modelo
        f_dist = kelly_distribution(d, odds)
        f_bin = binary_kelly(q, odds)
        assert f_bin > 0.0
        assert f_dist >= f_bin  # metade do risco nos meios resultados: aposta-se mais
        assert log_growth(d, odds, f_dist) >= log_growth(d, odds, f_bin)
        quarter_dist = CFG.alpha * f_dist
        quarter_bin = CFG.alpha * f_bin
        # Em α = 1/4 os dois estão do lado crescente de G: mais stake, mais E[log]
        assert log_growth(d, odds, quarter_dist) >= log_growth(d, odds, quarter_bin)


class TestSizing:
    def _cand(self, p: float, odds: float, event: str = "E1") -> BetCandidate:
        return BetCandidate("b", event, "R1", p, odds)

    def test_uses_tilted_distribution_and_alpha(self) -> None:
        d = selection_distribution(MATRIX, ah(-0.25), 0)
        cand = self._cand(0.58, 1.9)
        decision = size_new_bet_distribution(cand, d, (), CFG)
        tilted = tilt_distribution(d, 0.58)
        assert decision.expected_value == pytest.approx(0.58 * 1.9 - 1.0, abs=1e-15)
        assert decision.kelly_full == kelly_distribution(tilted, 1.9)
        assert decision.kelly_fractional == CFG.alpha * decision.kelly_full
        assert decision.stake_pct == min(decision.kelly_fractional, CFG.max_stake_pct)

    def test_binary_distribution_matches_binary_sizing(self) -> None:
        rng = np.random.default_rng(SEED + 1)
        opens = (OpenPosition("E1", "R1", 0.01), OpenPosition("E2", "R1", 0.015))
        for _ in range(200):
            p = float(rng.uniform(0.2, 0.8))
            odds = float(rng.uniform(1.3, 4.0))
            cand = self._cand(p, odds, ("E1", "E3")[int(rng.integers(0, 2))])
            d = SettlementDistribution(0.5, 0.0, 0.0, 0.0, 0.5)
            got = size_new_bet_distribution(cand, d, opens, CFG)
            ref = size_new_bet(cand, opens, CFG)
            assert got.kelly_full == pytest.approx(ref.kelly_full, abs=1e-14)
            assert got.stake_pct == pytest.approx(ref.stake_pct, abs=1e-14)
            assert got.adjustments == ref.adjustments
            assert got.correlation_factor == ref.correlation_factor

    def test_caps_and_correlation(self) -> None:
        d = SettlementDistribution(0.6, 0.0, 0.0, 0.3, 0.1)
        cand = self._cand(0.75, 2.2)
        big = size_new_bet_distribution(cand, d, (), CFG)
        assert big.stake_pct == CFG.max_stake_pct
        assert big.adjustments == (StakeAdjustment.CAPPED_BET,)
        opened = (OpenPosition("E1", "R1", 0.02),)
        same_event = size_new_bet_distribution(cand, d, opened, CFG)
        assert same_event.correlation_factor == pytest.approx(1 / 1.5, abs=1e-15)
        assert StakeAdjustment.CORRELATION_REDUCED in same_event.adjustments
        assert same_event.stake_pct <= CFG.max_event_pct - 0.02 + 1e-15
        full_round = tuple(OpenPosition(f"X{i}", "R1", 0.02) for i in range(5))
        capped = size_new_bet_distribution(cand, d, full_round, CFG)
        assert capped.stake_pct == 0.0
        assert StakeAdjustment.CAPPED_ROUND in capped.adjustments

    def test_no_edge(self) -> None:
        d = selection_distribution(MATRIX, ah(0.25), 1)
        decision = size_new_bet_distribution(self._cand(0.3, 2.0), d, (), CFG)
        assert decision.stake_pct == 0.0
        assert decision.adjustments == (StakeAdjustment.NO_EDGE,)
        assert decision.expected_value == pytest.approx(-0.4, abs=1e-15)
