"""CLV em odd e no-vig; identidade EV = (A + B)·(o·q − 1) provada por enumeração de resultados."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from evquant.core_contracts.errors import CausalityViolationError, SettlementError
from evquant.core_contracts.hashing import config_hash
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import (
    ClosingRecord,
    DecisionRecord,
    ExecutionRecord,
    MarketKey,
    MarketKind,
    ProbabilityQuote,
    ProbabilitySource,
)
from evquant.modeling_calibration.devig import DevigMethod, devig
from evquant.risk_bankroll.clv import (
    closing_line_value,
    execution_clv,
    expected_pnl_bounds,
    market_clv,
    refundable_share,
)
from evquant.risk_bankroll.settlement import grade, outcome_probabilities, settle_pnl

KICKOFF = datetime(2026, 3, 1, 20, 0, tzinfo=UTC)
T_DEC = KICKOFF - timedelta(hours=2)


def ah(line: float) -> MarketKey:
    return MarketKey(kind=MarketKind.ASIAN_HANDICAP, line=line)


def ou(line: float) -> MarketKey:
    return MarketKey(kind=MarketKind.OVER_UNDER, line=line)


def closing(market: MarketKey, odds: tuple[float, ...]) -> ClosingRecord:
    return ClosingRecord(
        match_id="m1",
        market=market,
        book_id="pinnacle",
        closing_odds=odds,
        closing_ts_utc=KICKOFF,
        kickoff_utc=KICKOFF,
        source="football_data",
    )


def poisson_pmf(mu_home: float, mu_away: float, n: int = 16) -> np.ndarray:
    k = np.arange(n)
    fact = np.array([math.factorial(int(i)) for i in k], dtype=np.float64)
    m = np.outer(np.exp(-mu_home) * mu_home**k / fact, np.exp(-mu_away) * mu_away**k / fact)
    return np.asarray(m / m.sum())


class TestClosingLineValue:
    def test_matches_js_reference_case(self) -> None:
        c = closing_line_value(2.2, [2.0, 1.85], 0)
        assert c.clv_odds == pytest.approx(0.1, abs=1e-12)
        p = float(devig([2.0, 1.85]).probabilities[0])
        assert c.p_close == p
        assert c.clv_no_vig == 2.2 * p - 1.0
        assert c.refundable_share == 0.0

    def test_three_way_uses_shin_by_default(self) -> None:
        c = closing_line_value(2.3, (2.1, 3.4, 3.6), 0)
        assert c.devig.method_used is DevigMethod.SHIN
        explicit = closing_line_value(2.3, (2.1, 3.4, 3.6), 0, DevigMethod.POWER)
        assert explicit.devig.method_used is DevigMethod.POWER

    @pytest.mark.parametrize(
        ("odds_exec", "sel", "share"),
        [(2.0, 2, 0.0), (2.0, -1, 0.0), (2.0, True, 0.0), (1.0, 0, 0.0), (math.inf, 0, 0.0),
         (math.nan, 0, 0.0), (2.0, 0, 1.5), (2.0, 0, math.nan)],
    )  # fmt: skip
    def test_invalid(self, odds_exec: float, sel: int, share: float) -> None:
        with pytest.raises(SettlementError):
            closing_line_value(odds_exec, (1.9, 1.95), sel, refundable_share=share)


class TestRefundableShare:
    @pytest.mark.parametrize(
        ("market", "share"),
        [
            (MarketKey(kind=MarketKind.ONE_X_TWO), 0.0),
            (ou(2.5), 0.0),
            (ou(2.25), 0.5),
            (ou(3.0), 1.0),
            (ah(0.0), 1.0),
            (ah(-1.0), 1.0),
            (ah(-0.25), 0.5),
            (ah(0.75), 0.5),
            (ah(-0.5), 0.0),
        ],
    )
    def test_share(self, market: MarketKey, share: float) -> None:
        assert refundable_share(market) == share


class TestQuarterLineIdentity:
    """Num mercado justo de dois lados na mesma linha, o EV exato (enumerando todos os resultados
    com a liquidação real, incluindo meio ganho/meio perdido/push) é (A + B)·CLV no-vig."""

    @pytest.mark.parametrize(("mu_h", "mu_a"), [(1.5, 1.1), (0.9, 1.6), (2.4, 0.7)])
    def test_ev_by_enumeration(self, mu_h: float, mu_a: float) -> None:
        pmf = poisson_pmf(mu_h, mu_a)
        markets = [ah(x / 4) for x in range(-8, 9)] + [ou(x / 4) for x in range(1, 17)]
        for market in markets:
            sides = [outcome_probabilities(pmf, market, s) for s in (0, 1)]
            q = [side.no_vig_probability() for side in sides]
            assert q[0] + q[1] == pytest.approx(1.0, abs=1e-12)
            fair_close = closing(market, (1.0 / q[0], 1.0 / q[1]))
            for sel in (0, 1):
                for odds_exec in (1.5, 1.91, 2.05, 3.4):
                    ev_enum = math.fsum(
                        float(pmf[h, a]) * settle_pnl(1.0, odds_exec, grade(market, sel, h, a))
                        for h in range(pmf.shape[0])
                        for a in range(pmf.shape[1])
                    )
                    c = market_clv(market, sel, odds_exec, fair_close)
                    assert c.p_close == pytest.approx(q[sel], abs=1e-9)
                    assert ev_enum == pytest.approx(sides[sel].at_risk * c.clv_no_vig, abs=1e-8)
                    low, high = expected_pnl_bounds(1.0, c)
                    assert low - 1e-8 <= ev_enum <= high + 1e-8

    def test_integer_and_quarter_lines_flag_non_positive_margin(self) -> None:
        sides = [outcome_probabilities(poisson_pmf(1.3, 1.3), ah(0.0), s) for s in (0, 1)]
        c = market_clv(
            ah(0.0), 0, 2.1, closing(ah(0.0), tuple(1 / s.no_vig_probability() for s in sides))
        )
        assert c.refundable_share == 1.0
        assert QualityFlag.NON_POSITIVE_MARGIN in c.devig.flags  # odds justas: sem margem


class TestMarketClv:
    def test_other_line_is_rejected(self) -> None:
        with pytest.raises(SettlementError, match="modelo de golos"):
            market_clv(ah(-0.25), 0, 2.0, closing(ah(-0.5), (2.1, 1.8)))

    def test_bounds_ordering(self) -> None:
        c = market_clv(ah(-0.25), 0, 1.80, closing(ah(-0.25), (1.95, 1.95)))
        assert c.clv_no_vig < 0
        low, high = expected_pnl_bounds(10.0, c)
        assert low == pytest.approx(10.0 * c.clv_no_vig)
        assert high == pytest.approx(5.0 * c.clv_no_vig)
        with pytest.raises(SettlementError):
            expected_pnl_bounds(-1.0, c)


def decision(market: MarketKey) -> DecisionRecord:
    fair = (0.52, 0.48)
    prob = ProbabilityQuote(
        match_id="m1",
        market=market,
        t_decision_utc=T_DEC,
        kickoff_utc=KICKOFF,
        devig_method="power",
        p_market_fair=fair,
        p_used=fair,
        p_source=ProbabilitySource.MARKET_FAIR,
        flags=(QualityFlag.MODEL_MISSING,),
    )
    return DecisionRecord(
        decision_id="d1",
        model_version="market-only/1",
        config_hash=config_hash({"alpha": 0.25}),
        t_decision_utc=T_DEC,
        kickoff_utc=KICKOFF,
        match_id="m1",
        market=market,
        outcome_index=0,
        book_id="bet365",
        odds_offered=2.0,
        probability=prob,
        ev=0.52 * 2.0 - 1.0,
        stake_pct=0.01,
        input_snapshot_ids=(1,),
        max_input_effective_ts_utc=T_DEC,
    )


def execution(at: datetime) -> ExecutionRecord:
    return ExecutionRecord(
        execution_id="e1",
        decision_id="d1",
        t_execution_utc=at,
        kickoff_utc=KICKOFF,
        book_id="bet365",
        odds_exec=2.0,
        stake_eur=10.0,
    )


class TestExecutionClv:
    def test_full_chain(self) -> None:
        market = ah(-0.25)
        c = execution_clv(
            decision(market), execution(T_DEC + timedelta(minutes=1)), closing(market, (1.9, 2.0))
        )
        assert c.refundable_share == 0.5
        assert c.clv_odds == pytest.approx(2.0 / 1.9 - 1.0)

    def test_execution_before_decision_is_causality_violation(self) -> None:
        market = ah(-0.25)
        with pytest.raises(CausalityViolationError):
            execution_clv(
                decision(market),
                execution(T_DEC - timedelta(seconds=1)),
                closing(market, (1.9, 2.0)),
            )
