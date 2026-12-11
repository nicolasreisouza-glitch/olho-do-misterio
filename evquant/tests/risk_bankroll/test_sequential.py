"""Dimensionamento sequencial (paridade com ``sizeNewBet`` do JS; casos à mão e propriedades)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from evquant.core_contracts.errors import (
    InvalidOddsError,
    InvalidPortfolioError,
    InvalidRiskConfigError,
)
from evquant.risk_bankroll.kelly import BetCandidate, KellyConfig, StakeAdjustment, size_stakes
from evquant.risk_bankroll.sequential import (
    OpenPosition,
    SequentialDecision,
    final_stake,
    min_value_odds,
    size_new_bet,
    validate_min_ev,
)

CFG = KellyConfig()
SEED = 20_261_211
OPEN_E1 = (OpenPosition("E1", "R", 0.02, "OVER"),)


def cand(p: float, odds: float, event: str, direction: str | None = None) -> BetCandidate:
    return BetCandidate("new", event, "R", p, odds, direction)


class TestHandCases:
    """Os mesmos casos de ``app/quant.test.mjs`` (o JS é a referência da app)."""

    def test_same_event_correlation_then_event_room(self) -> None:
        d = size_new_bet(cand(0.6, 3.0, "E1"), OPEN_E1, CFG)
        assert d.correlation_factor == 1 / 1.5
        assert d.stake_pct == pytest.approx(0.01, abs=1e-15)
        assert d.adjustments == (
            StakeAdjustment.CORRELATION_REDUCED,
            StakeAdjustment.CAPPED_BET,
            StakeAdjustment.CAPPED_EVENT,
        )
        assert d.used_event_pct == 0.02
        assert d.used_round_pct == 0.02

    def test_direction_correlation(self) -> None:
        d = size_new_bet(cand(0.52, 2.0, "E2", "OVER"), OPEN_E1, CFG)
        assert d.correlation_factor == 1 / 1.2
        assert d.stake_pct == pytest.approx(0.25 * 0.04 / 1.2, abs=1e-15)
        assert d.adjustments == (StakeAdjustment.CORRELATION_REDUCED,)

    def test_no_edge(self) -> None:
        d = size_new_bet(cand(0.4, 2.0, "E3"), OPEN_E1, CFG)
        assert d == SequentialDecision(
            expected_value=0.4 * 2.0 - 1.0,
            kelly_full=0.0,
            kelly_fractional=0.0,
            correlation_factor=1.0,
            stake_pct=0.0,
            adjustments=(StakeAdjustment.NO_EDGE,),
            used_event_pct=0.0,
            used_round_pct=0.02,
        )

    def test_round_full_leaves_no_room(self) -> None:
        full = tuple(OpenPosition(f"X{i}", "R", 0.02) for i in range(5))
        d = size_new_bet(cand(0.6, 3.0, "E9"), full, CFG)
        assert d.stake_pct == 0.0
        assert StakeAdjustment.CAPPED_ROUND in d.adjustments

    def test_other_rounds_and_events_do_not_count(self) -> None:
        elsewhere = (OpenPosition("Z", "R2", 0.02, "OVER"),)
        d = size_new_bet(cand(0.52, 2.0, "E2"), elsewhere, CFG)
        assert d.correlation_factor == 1.0
        assert d.used_event_pct == 0.0
        assert d.used_round_pct == 0.0


class TestAgreesWithPortfolioSizer:
    def test_bit_exact_without_open_positions(self) -> None:
        rng = np.random.default_rng(SEED)
        for _ in range(500):
            p = float(rng.uniform(0.02, 0.95))
            o = float(1.01 + rng.exponential(2.0))
            c = BetCandidate("a", "E", "R", p, o)
            (ref,) = size_stakes([c], CFG)
            got = size_new_bet(c, (), CFG)
            assert got.expected_value == ref.expected_value
            assert got.kelly_full == ref.kelly_full
            assert got.stake_pct == ref.stake_pct
            assert set(got.adjustments) == set(ref.adjustments)


class TestProperties:
    def test_caps_and_monotonicity(self) -> None:
        rng = np.random.default_rng(SEED + 1)
        events, rounds, dirs = ["E1", "E2", "E3"], ["R1", "R2"], [None, "OVER", "UNDER"]
        for _ in range(400):
            cfg = KellyConfig(
                alpha=float(rng.uniform(0.05, 1.0)),
                max_stake_pct=0.02,
                max_event_pct=0.03,
                max_round_pct=float(rng.choice([0.05, 0.10])),
                rho_event=float(rng.uniform(0, 1)),
                rho_round=float(rng.uniform(0, 0.3)),
                rho_direction=float(rng.uniform(0, 1)),
            )
            positions: list[OpenPosition] = []
            c = BetCandidate(
                "new",
                str(rng.choice(events)),
                str(rng.choice(rounds)),
                float(rng.uniform(0.05, 0.9)),
                float(1.05 + rng.exponential(1.5)),
                rng.choice(np.array(dirs, dtype=object)),
            )
            previous = size_new_bet(c, positions, cfg).stake_pct
            for _ in range(int(rng.integers(1, 8))):
                positions.append(
                    OpenPosition(
                        str(rng.choice(events)),
                        str(rng.choice(rounds)),
                        float(rng.uniform(0, 0.02)),
                        rng.choice(np.array(dirs, dtype=object)),
                    )
                )
                d = size_new_bet(c, positions, cfg)
                assert 0.0 <= d.stake_pct <= cfg.max_stake_pct
                assert d.stake_pct <= previous + 1e-18, "abrir apostas nunca aumenta a stake"
                if d.stake_pct > 0:
                    assert d.used_event_pct + d.stake_pct <= cfg.max_event_pct + 1e-15
                    assert d.used_round_pct + d.stake_pct <= cfg.max_round_pct + 1e-15
                previous = d.stake_pct


class TestMinEv:
    def test_min_value_odds_is_break_even_at_min_ev(self) -> None:
        assert min_value_odds(0.5, 0.02) == 2.04
        o = min_value_odds(0.37, 0.02)
        assert 0.37 * o - 1.0 == pytest.approx(0.02, abs=1e-15)

    def test_final_stake_zero_below_min(self) -> None:
        d = size_new_bet(cand(0.5, 2.03, "E"), (), CFG)
        assert 0 < d.expected_value < 0.02
        assert d.stake_pct > 0
        assert final_stake(d, 0.02) == 0.0
        assert final_stake(d, 0.0) == d.stake_pct

    @pytest.mark.parametrize("bad", [-0.01, 1.0, math.nan, math.inf, True])
    def test_bad_min_ev(self, bad: float) -> None:
        with pytest.raises(InvalidRiskConfigError):
            validate_min_ev(bad)

    @pytest.mark.parametrize("bad", [0.0, 1.0, math.nan, False])
    def test_bad_p_used(self, bad: float) -> None:
        with pytest.raises(InvalidRiskConfigError):
            min_value_odds(bad, 0.02)


class TestValidation:
    @pytest.mark.parametrize("stake", [-0.001, 1.5, math.nan, math.inf, True])
    def test_bad_stake(self, stake: float) -> None:
        with pytest.raises(InvalidPortfolioError):
            OpenPosition("E", "R", stake)

    @pytest.mark.parametrize(
        ("event", "round_id", "direction"), [("", "R", None), ("E", "", None), ("E", "R", "")]
    )
    def test_bad_ids(self, event: str, round_id: str, direction: str | None) -> None:
        with pytest.raises(InvalidPortfolioError):
            OpenPosition(event, round_id, 0.01, direction)

    def test_bad_candidate_odds(self) -> None:
        with pytest.raises(InvalidOddsError):
            size_new_bet(BetCandidate("a", "E", "R", 0.5, 1.0), (), CFG)
