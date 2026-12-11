"""Liquidação: 1X2, O/U e AH com push e linhas de quarto (meio ganho / meio perdido)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from evquant.core_contracts.errors import SettlementError
from evquant.core_contracts.schemas import MarketKey, MarketKind
from evquant.risk_bankroll.settlement import (
    BetResult,
    CalibrationCounts,
    _combine,
    _Leg,
    binary_outcome,
    calibration_counts,
    grade,
    line_legs,
    outcome_probabilities,
    settle_pnl,
)

W, L, V, HW, HL = (
    BetResult.WIN,
    BetResult.LOSS,
    BetResult.VOID,
    BetResult.HALF_WIN,
    BetResult.HALF_LOSS,
)
MIRROR = {W: L, L: W, V: V, HW: HL, HL: HW}
QUARTER_LINES = [x / 4 for x in range(-12, 13)]


def ah(line: float) -> MarketKey:
    return MarketKey(kind=MarketKind.ASIAN_HANDICAP, line=line)


def ou(line: float) -> MarketKey:
    return MarketKey(kind=MarketKind.OVER_UNDER, line=line)


class TestSettlePnl:
    def test_each_result(self) -> None:
        assert settle_pnl(10, 2.5, W) == 15.0
        assert settle_pnl(10, 2.5, HW) == 7.5
        assert settle_pnl(10, 2.5, V) == 0.0
        assert settle_pnl(10, 2.5, HL) == -5.0
        assert settle_pnl(10, 2.5, L) == -10.0

    @pytest.mark.parametrize(
        ("stake", "odds"), [(-1, 2.0), (math.nan, 2.0), (10, 1.0), (10, math.inf), (True, 2.0)]
    )
    def test_invalid(self, stake: float, odds: float) -> None:
        with pytest.raises(SettlementError):
            settle_pnl(stake, odds, W)


class TestLineLegs:
    @pytest.mark.parametrize(
        ("line", "legs"),
        [
            (-0.25, (-0.5, 0.0)),
            (0.25, (0.0, 0.5)),
            (-0.75, (-1.0, -0.5)),
            (0.75, (0.5, 1.0)),
            (2.25, (2.0, 2.5)),
            (2.75, (2.5, 3.0)),
            (0.0, (0.0,)),
            (-1.0, (-1.0,)),
            (0.5, (0.5,)),
        ],
    )
    def test_legs(self, line: float, legs: tuple[float, ...]) -> None:
        assert line_legs(line) == legs

    @pytest.mark.parametrize("line", [0.3, math.nan, math.inf])
    def test_invalid(self, line: float) -> None:
        with pytest.raises(SettlementError):
            line_legs(line)


class TestGrade:
    @pytest.mark.parametrize(
        ("market", "sel", "score", "expected"),
        [
            # AH −0,25 casa = ½ em 0 + ½ em −0,5
            (ah(-0.25), 0, (1, 0), W),
            (ah(-0.25), 0, (0, 0), HL),
            (ah(-0.25), 0, (0, 1), L),
            # o outro lado (fora +0,25)
            (ah(-0.25), 1, (0, 0), HW),
            (ah(-0.25), 1, (1, 0), L),
            (ah(-0.25), 1, (0, 1), W),
            # AH +0,25 casa = ½ em 0 + ½ em +0,5
            (ah(0.25), 0, (0, 0), HW),
            (ah(0.25), 0, (0, 1), L),
            (ah(0.25), 0, (2, 1), W),
            # linhas inteiras: push
            (ah(0.0), 0, (1, 1), V),
            (ah(-1.0), 0, (2, 0), W),
            (ah(-1.0), 0, (1, 0), V),
            (ah(-1.0), 0, (1, 1), L),
            # −0,75 e −1,25
            (ah(-0.75), 0, (2, 0), W),
            (ah(-0.75), 0, (1, 0), HW),
            (ah(-0.75), 0, (0, 0), L),
            (ah(-1.25), 0, (2, 0), W),
            (ah(-1.25), 0, (1, 0), HL),
            # meia-linha: nunca há push
            (ah(-0.5), 0, (0, 0), L),
            (ah(-0.5), 1, (0, 0), W),
            # O/U
            (ou(2.25), 0, (1, 1), HL),
            (ou(2.25), 1, (1, 1), HW),
            (ou(2.25), 0, (2, 1), W),
            (ou(2.75), 0, (2, 1), HW),
            (ou(2.75), 1, (2, 1), HL),
            (ou(2.75), 0, (1, 1), L),
            (ou(3.0), 0, (2, 1), V),
            (ou(2.5), 0, (2, 1), W),
            (ou(2.5), 1, (2, 1), L),
            # 1X2
            (MarketKey(kind=MarketKind.ONE_X_TWO), 0, (2, 1), W),
            (MarketKey(kind=MarketKind.ONE_X_TWO), 1, (1, 1), W),
            (MarketKey(kind=MarketKind.ONE_X_TWO), 2, (1, 1), L),
            (MarketKey(kind=MarketKind.ONE_X_TWO), 2, (0, 3), W),
        ],
    )
    def test_table(
        self, market: MarketKey, sel: int, score: tuple[int, int], expected: BetResult
    ) -> None:
        assert grade(market, sel, *score) is expected

    def test_two_sides_are_mirrors(self) -> None:
        for line in QUARTER_LINES:
            for h in range(7):
                for a in range(7):
                    home = grade(ah(line), 0, h, a)
                    assert grade(ah(line), 1, h, a) is MIRROR[home]
                    assert grade(ah(-line), 1, a, h) is home  # espelho casa/fora
                    if line > 0:
                        over = grade(ou(line), 0, h, a)
                        assert grade(ou(line), 1, h, a) is MIRROR[over]

    def test_quarter_line_pnl_is_two_half_stakes(self) -> None:
        for line in QUARTER_LINES:
            legs = line_legs(line)
            for h in range(6):
                for a in range(6):
                    whole = settle_pnl(10.0, 1.93, grade(ah(line), 0, h, a))
                    split = math.fsum(
                        settle_pnl(10.0 / len(legs), 1.93, grade(ah(leg), 0, h, a)) for leg in legs
                    )
                    assert whole == pytest.approx(split, abs=1e-12)

    @pytest.mark.parametrize(
        ("sel", "h", "a"), [(2, 1, 0), (-1, 1, 0), (True, 1, 0), (0, -1, 0), (0, 1, False)]
    )
    def test_invalid(self, sel: int, h: int, a: int) -> None:
        with pytest.raises(SettlementError):
            grade(ah(-0.25), sel, h, a)

    @pytest.mark.parametrize("legs", [(_Leg.WIN, _Leg.LOSS), (_Leg.PUSH, _Leg.PUSH)])
    def test_impossible_leg_combinations_fail_closed(self, legs: tuple[_Leg, ...]) -> None:
        with pytest.raises(SettlementError, match="impossível"):
            _combine(legs)


class TestCalibration:
    def test_binary_outcome(self) -> None:
        assert [binary_outcome(r) for r in (W, L, V, HW, HL)] == [1, 0, None, None, None]

    def test_counts(self) -> None:
        assert calibration_counts([W, L, L, V, HW, HL, HW]) == CalibrationCounts(3, 1, 3)
        assert calibration_counts([]) == CalibrationCounts(0, 0, 0)


def poisson_pmf(mu_home: float, mu_away: float, n: int = 16) -> np.ndarray:
    k = np.arange(n)
    fact = np.array([math.factorial(int(i)) for i in k], dtype=np.float64)
    ph = np.exp(-mu_home) * mu_home**k / fact
    pa = np.exp(-mu_away) * mu_away**k / fact
    m = np.outer(ph, pa)
    return np.asarray(m / m.sum())


class TestOutcomeProbabilities:
    def test_sums_to_one_and_fair_odds(self) -> None:
        pmf = poisson_pmf(1.5, 1.1)
        for line in QUARTER_LINES:
            probs = outcome_probabilities(pmf, ah(line), 0)
            total = probs.win + probs.half_win + probs.void + probs.half_loss + probs.loss
            assert total == pytest.approx(1.0, abs=1e-12)
            assert probs.expected_value(probs.fair_odds()) == pytest.approx(0.0, abs=1e-12)
            assert probs.no_vig_probability() == pytest.approx(1.0 / probs.fair_odds(), abs=1e-15)

    def test_quarter_line_has_half_results_and_no_full_void(self) -> None:
        probs = outcome_probabilities(poisson_pmf(1.4, 1.2), ah(-0.25), 0)
        assert probs.void == 0.0
        assert probs.half_loss > 0.0  # empates
        assert probs.half_win == 0.0

    def test_no_winning_chance(self) -> None:
        pmf = np.zeros((3, 3))
        pmf[0, 2] = 1.0
        probs = outcome_probabilities(pmf, ah(-0.5), 0)
        with pytest.raises(SettlementError, match="infinita"):
            probs.fair_odds()
        with pytest.raises(SettlementError):
            probs.expected_value(1.0)

    @pytest.mark.parametrize(
        "pmf",
        [
            [0.5, 0.5],
            [[0.5, 0.6]],
            [[-0.1, 1.1]],
            [[math.nan, 1.0]],
            [["a", "b"]],
            np.zeros((0, 3)),
        ],
    )
    def test_invalid_pmf(self, pmf: object) -> None:
        with pytest.raises(SettlementError):
            outcome_probabilities(pmf, ah(0.0), 0)  # type: ignore[arg-type]
