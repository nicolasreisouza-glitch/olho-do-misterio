"""Testes dos contratos pydantic (fronteiras imutáveis, ``extra="forbid"`` e causalidade)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from pydantic import ValidationError

from evquant.core_contracts.errors import CausalityViolationError
from evquant.core_contracts.hashing import config_hash
from evquant.core_contracts.numeric import logarithmic_pool
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import (
    ClosingRecord,
    DecisionRecord,
    ExecutionRecord,
    FeedBlend,
    FeedMarket,
    FeedMatch,
    FeedMatchModel,
    FeedQuote,
    MarketKey,
    MarketKind,
    MatchResult,
    MesaFeed,
    OddsQuote,
    ProbabilityQuote,
    ProbabilitySource,
    SourceFixtureRecord,
    SourceOddsRecord,
    SourceResultRecord,
    TeamMatchXg,
    check_closing,
    check_execution,
    is_quarter_line,
    line_error,
)

KICKOFF = datetime(2026, 3, 1, 20, 0, tzinfo=UTC)
T_DEC = KICKOFF - timedelta(hours=3)
HASH = config_hash({"alpha": 0.25})
X12 = MarketKey(kind=MarketKind.ONE_X_TWO)
FAIR = (0.5, 0.3, 0.2)


def fixture() -> SourceFixtureRecord:
    return SourceFixtureRecord(
        source="the_odds_api",
        competition_alias="soccer_epl",
        home_alias="Arsenal",
        away_alias="Chelsea",
        kickoff_utc=KICKOFF,
    )


def probability(**over: Any) -> ProbabilityQuote:
    data: dict[str, Any] = {
        "match_id": "m1",
        "market": X12,
        "t_decision_utc": T_DEC,
        "kickoff_utc": KICKOFF,
        "devig_method": "shin",
        "p_market_fair": FAIR,
        "p_used": FAIR,
        "p_source": ProbabilitySource.MARKET_FAIR,
        "flags": (QualityFlag.MODEL_MISSING,),
    }
    data.update(over)
    return ProbabilityQuote(**data)


def decision(**over: Any) -> DecisionRecord:
    data: dict[str, Any] = {
        "decision_id": "d1",
        "model_version": "market-only/1",
        "config_hash": HASH,
        "t_decision_utc": T_DEC,
        "kickoff_utc": KICKOFF,
        "match_id": "m1",
        "market": X12,
        "outcome_index": 0,
        "book_id": "bet365",
        "odds_offered": 2.1,
        "probability": probability(),
        "ev": 0.5 * 2.1 - 1.0,
        "stake_pct": 0.01,
        "input_snapshot_ids": (3, 7),
        "max_input_effective_ts_utc": T_DEC - timedelta(minutes=5),
    }
    data.update(over)
    return DecisionRecord(**data)


class TestMarketKey:
    def test_canonical_lines(self) -> None:
        assert MarketKey(kind=MarketKind.OVER_UNDER, line=2.5).outcomes == ("over", "under")
        assert MarketKey(kind=MarketKind.ASIAN_HANDICAP, line=-0.25).line == -0.25

    def test_negative_zero_becomes_zero(self) -> None:
        key = MarketKey(kind=MarketKind.ASIAN_HANDICAP, line=-0.0)
        assert key.line == 0.0
        assert str(key.line) == "0.0"
        assert key == MarketKey(kind=MarketKind.ASIAN_HANDICAP, line=0.0)

    @pytest.mark.parametrize(
        ("kind", "line"),
        [
            (MarketKind.ONE_X_TWO, 0.5),
            (MarketKind.OVER_UNDER, None),
            (MarketKind.OVER_UNDER, 0.0),
            (MarketKind.OVER_UNDER, 2.3),
            (MarketKind.ASIAN_HANDICAP, None),
            (MarketKind.ASIAN_HANDICAP, float("inf")),
        ],
    )
    def test_invalid_lines(self, kind: MarketKind, line: float | None) -> None:
        assert line_error(kind, line) is not None
        with pytest.raises(ValidationError):
            MarketKey(kind=kind, line=line)

    def test_frozen_and_closed(self) -> None:
        key = MarketKey(kind=MarketKind.OVER_UNDER, line=2.5)
        with pytest.raises(ValidationError):
            key.line = 3.5  # type: ignore[misc]
        with pytest.raises(ValidationError, match="Extra inputs"):
            MarketKey.model_validate({"kind": "OU", "line": 2.5, "x": 1})
        assert hash(key) == hash(MarketKey(kind=MarketKind.OVER_UNDER, line=2.5))


class TestSourceRecords:
    def test_valid_odds_record_sorts_flags(self) -> None:
        record = SourceOddsRecord(
            fixture=fixture(),
            market=X12,
            book_alias="pinnacle",
            odds=(2.0, 3.4, 3.9),
            source_ts_utc=T_DEC + timedelta(seconds=1),
            fetched_at_utc=T_DEC,
            effective_ts_utc=T_DEC + timedelta(seconds=1),
            flags=(QualityFlag.PROVIDER_STALE, QualityFlag.CLOCK_SKEW, QualityFlag.CLOCK_SKEW),
        )
        assert record.flags == (QualityFlag.CLOCK_SKEW, QualityFlag.PROVIDER_STALE)

    @pytest.mark.parametrize("odds", [(2.0, 3.4), (1.0, 3.4, 3.9), (2.0, float("nan"), 3.9)])
    def test_bad_odds_rejected(self, odds: tuple[float, ...]) -> None:
        with pytest.raises(ValidationError):
            SourceOddsRecord(
                fixture=fixture(),
                market=X12,
                book_alias="pinnacle",
                odds=odds,
                source_ts_utc=None,
                fetched_at_utc=T_DEC,
                effective_ts_utc=T_DEC,
            )

    def test_inconsistent_effective_ts_rejected(self) -> None:
        with pytest.raises(ValidationError, match="difere"):
            SourceOddsRecord(
                fixture=fixture(),
                market=X12,
                book_alias="pinnacle",
                odds=(2.0, 3.4, 3.9),
                source_ts_utc=None,
                fetched_at_utc=T_DEC,
                effective_ts_utc=T_DEC - timedelta(hours=1),
            )

    def test_naive_timestamp_rejected(self) -> None:
        with pytest.raises(ValidationError):
            SourceOddsRecord(
                fixture=fixture(),
                market=X12,
                book_alias="pinnacle",
                odds=(2.0, 3.4, 3.9),
                source_ts_utc=None,
                fetched_at_utc=datetime(2026, 3, 1, 12),
                effective_ts_utc=datetime(2026, 3, 1, 12),
            )

    def test_closing_after_kickoff_raises_causality(self) -> None:
        late = KICKOFF + timedelta(minutes=1)
        with pytest.raises(CausalityViolationError):
            SourceOddsRecord(
                fixture=fixture(),
                market=X12,
                book_alias="pinnacle",
                odds=(2.0, 3.4, 3.9),
                source_ts_utc=None,
                fetched_at_utc=late,
                effective_ts_utc=late,
                is_closing=True,
            )

    def test_same_teams_rejected(self) -> None:
        with pytest.raises(ValidationError, match="iguais"):
            SourceFixtureRecord(
                source="x",
                competition_alias="c",
                home_alias="A",
                away_alias="A",
                kickoff_utc=KICKOFF,
            )

    def test_result_known_before_kickoff_is_look_ahead(self) -> None:
        with pytest.raises(CausalityViolationError):
            SourceResultRecord(
                fixture=fixture(),
                home_goals=1,
                away_goals=0,
                fetched_at_utc=KICKOFF,
                effective_ts_utc=KICKOFF,
            )


class TestOddsQuote:
    def base(self, **over: Any) -> OddsQuote:
        data: dict[str, Any] = {
            "match_id": "m1",
            "kickoff_utc": KICKOFF,
            "market": X12,
            "book_id": "pinnacle",
            "odds": (2.0, 3.4, 3.9),
            "source": "oddspapi",
            "source_priority": 2,
            "ingestion_seq_id": 1,
            "source_ts_utc": None,
            "fetched_at_utc": T_DEC,
            "effective_ts_utc": T_DEC,
        }
        data.update(over)
        return OddsQuote(**data)

    def test_valid(self) -> None:
        assert self.base().odds == (2.0, 3.4, 3.9)

    @pytest.mark.parametrize(("field", "value"), [("source_priority", -1), ("ingestion_seq_id", 0)])
    def test_bounds(self, field: str, value: int) -> None:
        with pytest.raises(ValidationError):
            self.base(**{field: value})

    def test_closing_after_kickoff_raises_causality(self) -> None:
        late = KICKOFF + timedelta(seconds=1)
        with pytest.raises(CausalityViolationError):
            self.base(is_closing=True, fetched_at_utc=late, effective_ts_utc=late)


class TestProbabilityQuote:
    def test_market_only_requires_explicit_model_missing(self) -> None:
        with pytest.raises(ValidationError, match="MODEL_MISSING"):
            probability(flags=())

    def test_p_used_must_be_exactly_the_selected_source(self) -> None:
        with pytest.raises(ValidationError, match="p_used"):
            probability(p_used=(0.49, 0.31, 0.2))

    def test_model_source(self) -> None:
        model = (0.55, 0.25, 0.2)
        quote = probability(
            p_model=model,
            model_version="dc/1",
            p_used=model,
            p_source=ProbabilitySource.MODEL,
            flags=(),
        )
        assert quote.p_used == model
        with pytest.raises(ValidationError, match="model_version"):
            probability(p_model=model, p_used=model, p_source=ProbabilitySource.MODEL, flags=())
        with pytest.raises(ValidationError, match="MODEL_MISSING com p_model"):
            probability(p_model=model, model_version="dc/1")

    def test_distribution_must_sum_to_one(self) -> None:
        with pytest.raises(ValidationError, match="soma"):
            probability(p_market_fair=(0.5, 0.3, 0.3), p_used=(0.5, 0.3, 0.3))

    def test_decision_at_kickoff_is_causality_violation(self) -> None:
        with pytest.raises(CausalityViolationError):
            probability(t_decision_utc=KICKOFF)


class TestDecisionExecutionClosing:
    def test_valid_decision(self) -> None:
        assert decision().ev == pytest.approx(0.05)

    def test_input_after_decision_is_look_ahead(self) -> None:
        with pytest.raises(CausalityViolationError, match="look-ahead"):
            decision(max_input_effective_ts_utc=T_DEC + timedelta(microseconds=1))

    def test_ev_must_match(self) -> None:
        with pytest.raises(ValidationError, match="ev"):
            decision(ev=0.2)

    @pytest.mark.parametrize("ids", [(), (7, 3), (3, 3)])
    def test_snapshot_ids_sorted_unique(self, ids: tuple[int, ...]) -> None:
        with pytest.raises(ValidationError, match="input_snapshot_ids"):
            decision(input_snapshot_ids=ids)

    def test_probability_must_match_decision(self) -> None:
        with pytest.raises(ValidationError, match="não corresponde"):
            decision(match_id="m2")

    def test_execution_and_closing_chain(self) -> None:
        dec = decision()
        execution = ExecutionRecord(
            execution_id="e1",
            decision_id="d1",
            t_execution_utc=T_DEC + timedelta(minutes=2),
            kickoff_utc=KICKOFF,
            book_id="bet365",
            odds_exec=2.08,
            stake_eur=10.0,
        )
        closing = ClosingRecord(
            match_id="m1",
            market=X12,
            book_id="pinnacle",
            closing_odds=(1.95, 3.5, 4.1),
            closing_ts_utc=KICKOFF,
            kickoff_utc=KICKOFF,
            source="football_data",
        )
        check_execution(dec, execution)
        check_closing(dec, execution, closing)

    def test_execution_before_decision_rejected(self) -> None:
        execution = ExecutionRecord(
            execution_id="e1",
            decision_id="d1",
            t_execution_utc=T_DEC - timedelta(seconds=1),
            kickoff_utc=KICKOFF,
            book_id="bet365",
            odds_exec=2.08,
            stake_eur=10.0,
        )
        with pytest.raises(CausalityViolationError):
            check_execution(decision(), execution)

    def test_execution_at_kickoff_rejected(self) -> None:
        with pytest.raises(CausalityViolationError):
            ExecutionRecord(
                execution_id="e1",
                decision_id="d1",
                t_execution_utc=KICKOFF,
                kickoff_utc=KICKOFF,
                book_id="bet365",
                odds_exec=2.08,
                stake_eur=10.0,
            )

    def test_closing_after_kickoff_rejected(self) -> None:
        with pytest.raises(CausalityViolationError):
            ClosingRecord(
                match_id="m1",
                market=X12,
                book_id="pinnacle",
                closing_odds=(1.95, 3.5, 4.1),
                closing_ts_utc=KICKOFF + timedelta(seconds=1),
                kickoff_utc=KICKOFF,
                source="football_data",
            )


def feed_market(effective: datetime, **over: Any) -> FeedMarket:
    quote = FeedQuote(
        book="pinnacle", odds=(2.0, 3.4, 3.9), fetched_at_utc=effective, effective_ts_utc=effective
    )
    data: dict[str, Any] = {
        "market": MarketKind.ONE_X_TWO,
        "outcomes": ("home", "draw", "away"),
        "sharp": quote,
        "targets": (quote.model_copy(update={"book": "bet365"}),),
        "devig_method": "shin",
        "p_market_fair": FAIR,
        "p_used": FAIR,
        "p_source": ProbabilitySource.MARKET_FAIR,
        "flags": (QualityFlag.MODEL_MISSING,),
    }
    data.update(over)
    return FeedMarket(**data)


def feed(generated: datetime, effective: datetime, kickoff: datetime = KICKOFF) -> MesaFeed:
    return MesaFeed(
        generated_at_utc=generated,
        model_version="market-only/1",
        config_hash=HASH,
        matches=(
            FeedMatch(
                match_id="m1",
                competition="eng.premier_league",
                home="Arsenal",
                away="Chelsea",
                kickoff_utc=kickoff,
                markets=(feed_market(effective),),
            ),
        ),
    )


class TestMesaFeed:
    def test_valid_feed_roundtrips_json(self) -> None:
        original = feed(T_DEC, T_DEC - timedelta(minutes=1))
        assert original.schema_version == "mesa-feed/1"
        assert MesaFeed.model_validate_json(original.model_dump_json()) == original

    def test_quote_from_the_future_is_rejected(self) -> None:
        with pytest.raises(CausalityViolationError, match="look-ahead"):
            feed(T_DEC, T_DEC + timedelta(seconds=1))

    def test_started_match_is_rejected(self) -> None:
        with pytest.raises(CausalityViolationError, match="kickoff"):
            feed(KICKOFF, KICKOFF - timedelta(hours=1))

    def test_outcomes_must_be_canonical(self) -> None:
        with pytest.raises(ValidationError, match="canónicos"):
            feed_market(T_DEC, outcomes=("1", "X", "2"))

    def test_target_books_unique(self) -> None:
        quote = FeedQuote(
            book="bet365", odds=(2.0, 3.4, 3.9), fetched_at_utc=T_DEC, effective_ts_utc=T_DEC
        )
        with pytest.raises(ValidationError, match="repetidas"):
            feed_market(T_DEC, targets=(quote, quote))

    def test_unknown_field_rejected(self) -> None:
        data = feed(T_DEC, T_DEC).model_dump(mode="json")
        data["extra"] = 1
        with pytest.raises(ValidationError, match="Extra inputs"):
            MesaFeed.model_validate(data)


# --------------------------------------------------------------------------- resultados e xG


def match_result(**over: Any) -> MatchResult:
    data: dict[str, Any] = {
        "match_id": "m1",
        "competition_id": "eng.premier_league",
        "home_team_id": "eng.arsenal",
        "away_team_id": "eng.chelsea",
        "kickoff_utc": KICKOFF,
        "effective_ts_utc": KICKOFF + timedelta(hours=3),
        "home_goals": 2,
        "away_goals": 1,
    }
    data.update(over)
    return MatchResult(**data)


def team_xg(**over: Any) -> TeamMatchXg:
    data: dict[str, Any] = {
        "match_id": "m1",
        "team_id": "eng.arsenal",
        "opponent_id": "eng.chelsea",
        "is_home": True,
        "kickoff_utc": KICKOFF,
        "effective_ts_utc": KICKOFF + timedelta(hours=24),
        "source": "understat",
        "npxg_for": 1.4,
        "npxg_against": 0.6,
    }
    data.update(over)
    return TeamMatchXg(**data)


class TestMatchResultAndXg:
    def test_valid(self) -> None:
        assert match_result().home_goals == 2
        assert team_xg().xgot_for is None

    def test_result_known_at_or_before_kickoff_is_look_ahead(self) -> None:
        with pytest.raises(CausalityViolationError):
            match_result(effective_ts_utc=KICKOFF)
        with pytest.raises(CausalityViolationError):
            team_xg(effective_ts_utc=KICKOFF - timedelta(minutes=1))

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("home_goals", -1),
            ("home_goals", 1.0),
            ("home_goals", True),
            ("away_team_id", "eng.arsenal"),
        ],
    )
    def test_invalid_result(self, field: str, value: object) -> None:
        with pytest.raises(ValidationError):
            match_result(**{field: value})

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("npxg_for", -0.1),
            ("npxg_for", float("nan")),
            ("xgot_for", "1.0"),
            ("opponent_id", "eng.arsenal"),
        ],
    )
    def test_invalid_xg(self, field: str, value: object) -> None:
        with pytest.raises(ValidationError):
            team_xg(**{field: value})


@pytest.mark.parametrize(
    ("line", "quarter"),
    [
        (None, False),
        (0.0, False),
        (0.25, True),
        (-0.75, True),
        (-1.0, False),
        (2.5, False),
        (2.25, True),
    ],
)
def test_is_quarter_line(line: float | None, quarter: bool) -> None:
    assert is_quarter_line(line) is quarter


# --------------------------------------------------------------------------- mesa-feed/2

RAW = (0.55, 0.25, 0.20)


def blended_market(effective: datetime, weight: float = 0.3, **over: Any) -> FeedMarket:
    pooled = logarithmic_pool(RAW, FAIR, weight)
    flags = (QualityFlag.BLEND_MARKET_ONLY,) if weight == 0.0 else ()
    blend = FeedBlend(
        p_model_raw=RAW,
        weight=weight,
        oos_skill=0.4,
        oos_matches=300,
        model_freshness=0.8,
        market_freshness=0.95,
        tau_factor=1.5,
    )
    data: dict[str, Any] = {
        "p_model": pooled,
        "model_version": "dixon-coles/1+logpool-blend/1",
        "p_used": pooled,
        "p_source": ProbabilitySource.MODEL,
        "blend": blend,
        "flags": flags,
    }
    data.update(over)
    return feed_market(effective, **data)


def match_model(**over: Any) -> FeedMatchModel:
    data: dict[str, Any] = {
        "model_version": "dixon-coles/1",
        "fit_t_decision_utc": T_DEC,
        "lambda_home": 1.6,
        "lambda_away": 1.1,
        "rho": -0.08,
        "max_goals": 14,
        "flags": (QualityFlag.XG_MISSING,),
    }
    data.update(over)
    return FeedMatchModel(**data)


def feed_v2(
    markets: tuple[FeedMarket, ...], model: FeedMatchModel | None, version: str = "mesa-feed/2"
) -> MesaFeed:
    return MesaFeed(
        schema_version=version,  # type: ignore[arg-type]
        generated_at_utc=T_DEC,
        model_version="dixon-coles/1+logpool-blend/1",
        config_hash=HASH,
        matches=(
            FeedMatch(
                match_id="m1",
                competition="eng.premier_league",
                home="Arsenal",
                away="Chelsea",
                kickoff_utc=KICKOFF,
                markets=markets,
                model=model,
            ),
        ),
    )


class TestMesaFeedV2:
    def test_valid_v2_roundtrips(self) -> None:
        original = feed_v2((blended_market(T_DEC),), match_model())
        assert MesaFeed.model_validate_json(original.model_dump_json()) == original

    def test_p_model_must_be_the_pool(self) -> None:
        with pytest.raises(ValidationError, match="pool"):
            blended_market(T_DEC, p_model=RAW, p_used=RAW)

    def test_market_only_flag_iff_zero_weight(self) -> None:
        zero = blended_market(T_DEC, weight=0.0)
        assert zero.p_model == FAIR
        with pytest.raises(ValidationError, match="BLEND_MARKET_ONLY"):
            blended_market(T_DEC, weight=0.0, flags=())
        with pytest.raises(ValidationError, match="BLEND_MARKET_ONLY"):
            blended_market(T_DEC, flags=(QualityFlag.BLEND_MARKET_ONLY,))

    def test_blend_requires_p_model_and_flags_require_blend(self) -> None:
        with pytest.raises(ValidationError, match="exige p_model"):
            blended_market(
                T_DEC,
                p_model=None,
                model_version=None,
                p_used=FAIR,
                p_source=ProbabilitySource.MARKET_FAIR,
                flags=(QualityFlag.MODEL_MISSING,),
            )
        with pytest.raises(ValidationError, match="sem bloco"):
            feed_market(T_DEC, flags=(QualityFlag.MODEL_MISSING, QualityFlag.OOS_INSUFFICIENT))

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("weight", 1.5),
            ("weight", -0.1),
            ("oos_matches", -1),
            ("model_freshness", 0.0),
            ("tau_factor", 0.5),
        ],
    )
    def test_blend_field_bounds(self, field: str, value: float) -> None:
        data = blended_market(T_DEC).blend
        assert data is not None
        with pytest.raises(ValidationError):
            FeedBlend(**{**data.model_dump(), field: value})

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("lambda_home", 0.0),
            ("rho", 1.5),
            ("max_goals", 0),
            ("max_goals", 31),
            ("lambda_away", float("inf")),
        ],
    )
    def test_match_model_bounds(self, field: str, value: float) -> None:
        with pytest.raises(ValidationError):
            match_model(**{field: value})

    def test_v1_cannot_carry_v2_fields(self) -> None:
        with pytest.raises(ValidationError, match="não existe"):
            feed_v2((feed_market(T_DEC),), match_model(), version="mesa-feed/1")
        with pytest.raises(ValidationError, match="não existe"):
            feed_v2((blended_market(T_DEC),), None, version="mesa-feed/1")

    def test_model_fit_from_the_future_is_look_ahead(self) -> None:
        with pytest.raises(CausalityViolationError, match="ajuste"):
            feed_v2(
                (blended_market(T_DEC),),
                match_model(fit_t_decision_utc=T_DEC + timedelta(seconds=1)),
            )

    def test_quarter_lines_need_the_kelly_flag_in_v2(self) -> None:
        quote = FeedQuote(
            book="pinnacle", odds=(1.9, 2.0), fetched_at_utc=T_DEC, effective_ts_utc=T_DEC
        )
        ah: dict[str, Any] = {
            "market": MarketKind.ASIAN_HANDICAP,
            "line": -0.25,
            "outcomes": ("home", "away"),
            "sharp": quote,
            "targets": (),
            "p_market_fair": (0.51, 0.49),
            "p_used": (0.51, 0.49),
        }
        flagged = feed_market(
            T_DEC, **ah, flags=(QualityFlag.MODEL_MISSING, QualityFlag.KELLY_BINARY_APPROX)
        )
        assert feed_v2((flagged,), None).matches[0].markets[0] == flagged
        plain = feed_market(T_DEC, **ah)
        with pytest.raises(ValidationError, match="KELLY_BINARY_APPROX"):
            feed_v2((plain,), None)
        assert feed_v2((plain,), None, version="mesa-feed/1").schema_version == "mesa-feed/1"
        with pytest.raises(ValidationError, match=r"x\.25/x\.75"):
            feed_market(T_DEC, flags=(QualityFlag.MODEL_MISSING, QualityFlag.KELLY_BINARY_APPROX))
