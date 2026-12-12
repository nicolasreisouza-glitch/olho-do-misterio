"""Múltiplas numa só casa: independência, produto, Kelly conservador e exposição por jogo/jornada
(paridade com ``multipleOf``/``sizeMultiple``/``projectPositions`` verificada em
``app/quant.test.mjs``)."""

from __future__ import annotations

import pytest

from evquant.core_contracts.errors import InvalidPortfolioError, InvalidRiskConfigError
from evquant.risk_bankroll.kelly import BetCandidate, KellyConfig, StakeAdjustment
from evquant.risk_bankroll.multiples import (
    Leg,
    MultipleConfig,
    Position,
    expected_log_growth,
    multiple_of,
    multiple_problem,
    project_positions,
    settle_multiple,
    size_multiple,
)
from evquant.risk_bankroll.sequential import OpenPosition, size_new_bet

CFG = KellyConfig()
MCFG = MultipleConfig()


def leg(
    match: str,
    p: float,
    odds: float,
    *,
    book: str = "casa",
    teams: tuple[str, str] | None = None,
    line: float | None = None,
    round_id: str = "R",
) -> Leg:
    return Leg(
        match, match, round_id, teams or (f"{match}-casa", f"{match}-fora"), book, line, p, odds
    )


class TestIndependence:
    def test_valid_double(self) -> None:
        assert multiple_problem([leg("a", 0.5, 2.1), leg("b", 0.5, 2.1)]) is None

    @pytest.mark.parametrize(
        ("legs", "fragment"),
        [
            ([leg("a", 0.5, 2.1)], "de 2 a 5"),
            ([leg(c, 0.5, 2.1) for c in "abcdef"], "de 2 a 5"),
            ([leg("a", 0.5, 2.1), leg("b", 0.5, 2.1, book="outra")], "mesma casa"),
            ([leg("a", 0.5, 2.1), leg("a", 0.3, 3.0)], "mesmo jogo"),
            (
                [leg("a", 0.5, 2.1, teams=("X", "Y")), leg("b", 0.5, 2.1, teams=("Y", "Z"))],
                "equipa",
            ),
            ([leg("a", 0.5, 2.1), leg("b", 0.5, 2.1, line=-0.25)], "quarto"),
        ],
    )
    def test_problems(self, legs: list[Leg], fragment: str) -> None:
        problem = multiple_problem(legs)
        assert problem is not None
        assert fragment in problem
        with pytest.raises(InvalidPortfolioError):
            multiple_of(legs)

    def test_half_lines_are_allowed(self) -> None:
        assert (
            multiple_problem([leg("a", 0.5, 2.1, line=2.5), leg("b", 0.5, 2.1, line=-1.0)]) is None
        )


class TestProduct:
    def test_products_in_leg_order(self) -> None:
        m = multiple_of([leg("a", 0.55, 2.0), leg("b", 0.5, 2.2), leg("c", 0.6, 1.9)])
        assert m.p == 0.55 * 0.5 * 0.6
        assert m.odds == 2.0 * 2.2 * 1.9
        assert m.expected_value == m.p * m.odds - 1.0
        assert m.kelly_full == pytest.approx(m.p - (1 - m.p) / (m.odds - 1))
        assert m.book == "casa"

    def test_negative_ev_has_no_kelly(self) -> None:
        m = multiple_of([leg("a", 0.4, 2.0), leg("b", 0.4, 2.0)])
        assert m.expected_value < 0
        assert m.kelly_full == 0.0
        d = size_multiple(m, [], CFG, MCFG)
        assert d.stake_pct == 0.0
        assert d.adjustments == (StakeAdjustment.NO_EDGE,)


class TestSizing:
    def test_alpha_and_cap(self) -> None:
        small = multiple_of([leg("a", 0.52, 2.0), leg("b", 0.52, 2.0)])
        d = size_multiple(small, [], CFG, MCFG)
        assert d.stake_pct == 0.10 * small.kelly_full < 0.01
        assert d.adjustments == ()
        big = multiple_of([leg("a", 0.7, 2.0), leg("b", 0.7, 2.0)])
        d = size_multiple(big, [], CFG, MCFG)
        assert d.stake_pct == 0.01
        assert d.adjustments == (StakeAdjustment.CAPPED_BET,)

    def test_counts_against_every_event_and_round(self) -> None:
        m = multiple_of([leg("a", 0.7, 2.0, round_id="R1"), leg("b", 0.7, 2.0, round_id="R2")])
        positions = [Position(("b",), ("R2",), 0.025)]
        d = size_multiple(m, positions, CFG, MCFG)
        assert d.correlation_factor == 1 / (1 + 0.5)
        assert d.stake_pct == pytest.approx(0.005, abs=1e-15)
        assert d.adjustments[-1] is StakeAdjustment.CAPPED_EVENT
        full_round = [Position((f"x{i}",), ("R1",), 0.02) for i in range(5)]
        d = size_multiple(m, full_round, CFG, MCFG)
        assert d.stake_pct == 0.0
        assert StakeAdjustment.CAPPED_ROUND in d.adjustments

    def test_cap_cannot_exceed_event_cap(self) -> None:
        m = multiple_of([leg("a", 0.7, 2.0), leg("b", 0.7, 2.0)])
        with pytest.raises(InvalidRiskConfigError, match="teto da múltipla"):
            size_multiple(m, [], CFG, MultipleConfig(alpha=0.1, max_stake_pct=0.05))

    @pytest.mark.parametrize("bad", [{"alpha": 0.0}, {"alpha": 1.5}, {"max_stake_pct": 0.0},
                                     {"alpha": float("nan")}, {"max_stake_pct": True}])  # fmt: skip
    def test_invalid_config(self, bad: dict[str, float]) -> None:
        with pytest.raises(InvalidRiskConfigError):
            MultipleConfig(**bad)


class TestPositions:
    def test_projection_keeps_single_sums(self) -> None:
        positions = [
            Position(("E1",), ("R",), 0.02),
            Position(("E2", "E1"), ("R", "S"), 0.01),
            Position(("E3",), ("S",), 0.015, "OVER"),
        ]
        projected = project_positions(positions, "E1", "R")
        assert projected == (
            OpenPosition("E1", "R", 0.02),
            OpenPosition("E1", "R", 0.01),
            OpenPosition("E3", "S", 0.015, "OVER"),
        )
        d = size_new_bet(BetCandidate("n", "E1", "R", 0.6, 3.0), projected, CFG)
        assert d.used_event_pct == 0.03
        assert d.stake_pct == 0.0

    def test_invalid_position(self) -> None:
        with pytest.raises(InvalidPortfolioError):
            Position((), ("R",), 0.01)
        with pytest.raises(InvalidPortfolioError):
            Position(("E",), ("R",), 1.5)

    def test_invalid_leg(self) -> None:
        with pytest.raises(InvalidPortfolioError):
            Leg("", "e", "R", ("A", "B"), "casa", None, 0.5, 2.0)


def test_expected_log_growth() -> None:
    assert expected_log_growth(0.5, 2.0, 0.0) == 0.0
    assert expected_log_growth(0.6, 2.0, 0.2) > 0.0 > expected_log_growth(0.4, 2.0, 0.2)


class TestSettlement:
    def test_all_win(self) -> None:
        assert settle_multiple(10.0, [2.0, 1.5], ["win", "win"]) == 10.0 * (3.0 - 1.0)

    def test_any_loss_loses_stake(self) -> None:
        assert settle_multiple(10.0, [2.0, 1.5, 3.0], ["win", "loss", "void"]) == -10.0

    def test_void_leg_leaves_product(self) -> None:
        assert settle_multiple(10.0, [2.0, 1.5], ["void", "win"]) == pytest.approx(5.0)
        assert settle_multiple(10.0, [2.0, 1.5], ["void", "void"]) == 0.0

    @pytest.mark.parametrize(("odds", "results"), [([2.0], []), ([2.0], ["half_win"]), ([], [])])
    def test_invalid(self, odds: list[float], results: list[str]) -> None:
        with pytest.raises(InvalidPortfolioError):
            settle_multiple(10.0, odds, results)
