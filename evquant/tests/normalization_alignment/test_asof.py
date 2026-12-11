"""Join as-of: seleção causal, desempates, estados e testes adversariais anti-fuga."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from evquant.core_contracts.errors import AlignmentAmbiguityError, CausalityViolationError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import MarketKey, MarketKind, OddsQuote
from evquant.normalization_alignment.asof import (
    AsOfKey,
    AsOfStatus,
    asof_select,
    filter_asof,
    max_input_effective_ts,
    select_closing,
)

KICKOFF = datetime(2026, 3, 1, 20, 0, tzinfo=UTC)
T_DEC = KICKOFF - timedelta(hours=2)
STALE_AFTER = timedelta(hours=1)
X12 = MarketKey(kind=MarketKind.ONE_X_TWO)


def quote(effective: datetime, odds0: float = 2.0, **over: Any) -> OddsQuote:
    data: dict[str, Any] = {
        "match_id": "m1",
        "kickoff_utc": KICKOFF,
        "market": X12,
        "book_id": "pinnacle",
        "odds": (odds0, 3.4, 3.9),
        "source": "oddspapi",
        "source_priority": 1,
        "ingestion_seq_id": 1,
        "source_ts_utc": None,
        "fetched_at_utc": effective,
        "effective_ts_utc": effective,
    }
    data.update(over)
    return OddsQuote(**data)


def select(quotes: list[OddsQuote], t: datetime = T_DEC, **kw: Any) -> list[Any]:
    return list(asof_select(quotes, t_decision_utc=t, max_staleness=STALE_AFTER, **kw))


def test_latest_eligible_record_wins() -> None:
    quotes = [
        quote(T_DEC - timedelta(minutes=30), 2.1, ingestion_seq_id=1),
        quote(T_DEC - timedelta(minutes=5), 2.2, ingestion_seq_id=2),
        quote(T_DEC - timedelta(minutes=10), 2.3, ingestion_seq_id=3),
    ]
    (result,) = select(quotes)
    assert result.status is AsOfStatus.SELECTED
    assert result.usable
    assert result.quote.odds[0] == 2.2
    assert result.age_seconds == 300.0
    assert result.future_excluded == 0
    assert result.flags == ()


def test_record_exactly_at_decision_time_is_eligible() -> None:
    (result,) = select([quote(T_DEC)])
    assert result.status is AsOfStatus.SELECTED
    assert result.age_seconds == 0.0


class TestAntiLeakage:
    def test_future_records_never_selected(self) -> None:
        past = quote(T_DEC - timedelta(minutes=20), 2.0, ingestion_seq_id=1)
        future = [
            quote(T_DEC + timedelta(microseconds=1), 9.0, ingestion_seq_id=2, source_priority=99),
            quote(T_DEC + timedelta(minutes=30), 8.0, ingestion_seq_id=3),
        ]
        (result,) = select([past, *future])
        assert result.quote == past
        assert result.future_excluded == 2
        assert QualityFlag.FUTURE_EXCLUDED in result.flags

    def test_only_future_records_is_missing(self) -> None:
        (result,) = select([quote(T_DEC + timedelta(seconds=1))])
        assert result.status is AsOfStatus.MISSING
        assert result.quote is None
        assert set(result.flags) == {QualityFlag.MISSING, QualityFlag.FUTURE_EXCLUDED}

    def test_selection_is_invariant_to_any_future_data(self) -> None:
        rng = random.Random(1234)
        past = [
            quote(T_DEC - timedelta(minutes=m), 1.5 + m / 100, ingestion_seq_id=m)
            for m in range(1, 40)
        ]
        baseline = select(past)[0].quote
        for trial in range(25):
            future = [
                quote(
                    T_DEC + timedelta(seconds=rng.randint(1, 7000)),
                    10.0 + trial,
                    ingestion_seq_id=1000 + trial * 10 + i,
                    source_priority=rng.randint(0, 50),
                )
                for i in range(rng.randint(1, 8))
            ]
            mixed = past + future
            rng.shuffle(mixed)
            assert select(mixed)[0].quote == baseline

    def test_decision_at_or_after_kickoff_returns_nothing(self) -> None:
        quotes = [quote(T_DEC)]
        for t in (KICKOFF, KICKOFF + timedelta(minutes=1)):
            (result,) = select(quotes, t=t)
            assert result.status is AsOfStatus.AFTER_KICKOFF
            assert result.quote is None
            assert QualityFlag.AFTER_KICKOFF in result.flags

    def test_closing_quotes_are_not_decision_inputs(self) -> None:
        closing = quote(KICKOFF, 1.9, is_closing=True, ingestion_seq_id=5)
        (result,) = select([closing], t=KICKOFF - timedelta(seconds=1))
        assert result.status is AsOfStatus.MISSING

    def test_closing_after_kickoff_cannot_even_be_built(self) -> None:
        with pytest.raises(CausalityViolationError):
            quote(KICKOFF + timedelta(seconds=1), is_closing=True)

    def test_closing_after_kickoff_rejected_by_select_closing(self) -> None:
        legit = quote(KICKOFF, is_closing=True)
        forged = legit.model_construct(
            **{**legit.__dict__, "effective_ts_utc": KICKOFF + timedelta(minutes=1)}
        )
        with pytest.raises(CausalityViolationError, match="posterior ao kickoff"):
            select_closing([legit, forged], AsOfKey.of_quote(legit))

    def test_max_input_effective_never_exceeds_decision(self) -> None:
        rng = random.Random(99)
        quotes = [
            quote(
                T_DEC + timedelta(minutes=rng.randint(-50, 50)),
                2.0 + i / 100,
                book_id=f"b{i % 4}",
                ingestion_seq_id=i + 1,
            )
            for i in range(60)
        ]
        results = select(quotes)
        assert max_input_effective_ts(results) <= T_DEC
        for result in results:
            if result.quote is not None:
                assert result.quote.effective_ts_utc <= T_DEC


def test_staleness() -> None:
    (result,) = select([quote(T_DEC - STALE_AFTER - timedelta(seconds=1))])
    assert result.status is AsOfStatus.STALE
    assert not result.usable
    assert result.quote is not None  # devolvida só para auditoria
    assert QualityFlag.STALE in result.flags
    (edge,) = select([quote(T_DEC - STALE_AFTER)])
    assert edge.status is AsOfStatus.SELECTED


def test_tie_break_priority_then_seq() -> None:
    at = T_DEC - timedelta(minutes=5)
    low = quote(at, 2.0, source="the_odds_api", source_priority=1, ingestion_seq_id=50)
    high = quote(at, 2.5, source="oddspapi", source_priority=2, ingestion_seq_id=10)
    assert select([high, low])[0].quote == high
    first = quote(at, 2.0, ingestion_seq_id=3)
    later = quote(at, 2.6, ingestion_seq_id=4)
    assert select([later, first])[0].quote == later


def test_exact_tie_with_different_odds_is_ambiguous() -> None:
    at = T_DEC - timedelta(minutes=5)
    with pytest.raises(AlignmentAmbiguityError):
        select([quote(at, 2.0), quote(at, 2.1)])
    # Empate exato com as mesmas odds é inofensivo.
    (result,) = select([quote(at, 2.0), quote(at, 2.0)])
    assert result.status is AsOfStatus.SELECTED


def test_tie_below_the_winner_is_irrelevant() -> None:
    at = T_DEC - timedelta(minutes=5)
    (result,) = select([quote(at, 2.0), quote(at, 2.1), quote(T_DEC, 2.2)])
    assert result.quote is not None
    assert result.quote.odds[0] == 2.2


def test_keys_are_independent_and_sorted() -> None:
    ou = MarketKey(kind=MarketKind.OVER_UNDER, line=2.5)
    quotes = [
        quote(T_DEC - timedelta(minutes=1), book_id="bet365"),
        quote(T_DEC - timedelta(minutes=2), market=ou, odds=(1.9, 1.95)),
        quote(T_DEC - timedelta(minutes=3), match_id="m0"),
    ]
    results = select(quotes)
    assert [(r.key.match_id, r.key.market_kind, r.key.book_id) for r in results] == [
        ("m0", "1X2", "pinnacle"),
        ("m1", "1X2", "bet365"),
        ("m1", "OU", "pinnacle"),
    ]
    assert all(r.status is AsOfStatus.SELECTED for r in results)


def test_expected_keys_without_data_are_missing() -> None:
    wanted = AsOfKey.of("m9", X12, "pinnacle")
    results = select([quote(T_DEC)], expected=[wanted])
    by_key = {r.key: r for r in results}
    assert by_key[wanted].status is AsOfStatus.MISSING
    assert by_key[wanted].flags == (QualityFlag.MISSING,)


def test_line_is_part_of_the_key() -> None:
    zero = AsOfKey.of("m", MarketKey(kind=MarketKind.ASIAN_HANDICAP, line=0.0), "b")
    neg = AsOfKey.of("m", MarketKey(kind=MarketKind.ASIAN_HANDICAP, line=-0.0), "b")
    x12 = AsOfKey.of("m", X12, "b")
    assert zero == neg
    assert zero != x12


def test_quote_flags_are_propagated() -> None:
    (result,) = select([quote(T_DEC, flags=(QualityFlag.PROVIDER_STALE,))])
    assert result.flags == (QualityFlag.PROVIDER_STALE,)


def test_invalid_arguments() -> None:
    with pytest.raises(ValueError, match="max_staleness"):
        asof_select([], t_decision_utc=T_DEC, max_staleness=timedelta(0))
    with pytest.raises(ValueError, match="kickoffs diferentes"):
        select([quote(T_DEC), quote(T_DEC, kickoff_utc=KICKOFF + timedelta(hours=1))])
    with pytest.raises(ValueError, match="utilizável"):
        max_input_effective_ts([])
    assert select([]) == []


def test_select_closing() -> None:
    key = AsOfKey.of_quote(quote(T_DEC))
    assert select_closing([quote(T_DEC)], key) is None
    early = quote(KICKOFF - timedelta(minutes=10), 1.95, is_closing=True, ingestion_seq_id=1)
    final = quote(KICKOFF, 1.9, is_closing=True, ingestion_seq_id=2, source="football_data")
    record = select_closing([final, early, quote(T_DEC)], key)
    assert record is not None
    assert record.closing_odds == (1.9, 3.4, 3.9)
    assert record.closing_ts_utc == KICKOFF
    assert record.source == "football_data"
    twin = quote(KICKOFF, 1.8, is_closing=True, ingestion_seq_id=2)
    with pytest.raises(AlignmentAmbiguityError):
        select_closing([final, twin], key)


# --------------------------------------------------------------------------- filtro genérico


class TestFilterAsof:
    STAMPS = (
        T_DEC - timedelta(days=3),
        T_DEC,
        T_DEC + timedelta(seconds=1),
        T_DEC - timedelta(hours=1),
        KICKOFF + timedelta(hours=2),
    )

    def run(self, **kw: Any) -> Any:
        return filter_asof(list(self.STAMPS), t_decision_utc=T_DEC, effective_ts=lambda s: s, **kw)

    def test_keeps_only_known_records_in_input_order(self) -> None:
        out = self.run()
        assert out.records == (self.STAMPS[0], self.STAMPS[1], self.STAMPS[3])
        assert out.future_excluded == 2
        assert out.flags == (QualityFlag.FUTURE_EXCLUDED,)
        assert out.max_effective_ts_utc == T_DEC

    def test_empty_and_clean(self) -> None:
        nothing: list[datetime] = []
        empty = filter_asof(nothing, t_decision_utc=T_DEC, effective_ts=lambda s: s)
        assert empty.records == ()
        assert empty.max_effective_ts_utc is None
        assert empty.flags == ()

    def test_decision_must_precede_kickoff(self) -> None:
        assert self.run(kickoff_utc=KICKOFF).future_excluded == 2
        with pytest.raises(CausalityViolationError, match="kickoff"):
            filter_asof([], t_decision_utc=KICKOFF, effective_ts=lambda s: s, kickoff_utc=KICKOFF)

    def test_naive_timestamps_are_rejected(self) -> None:
        naive = T_DEC.replace(tzinfo=None)
        with pytest.raises(ValueError, match="naive"):
            filter_asof([naive], t_decision_utc=T_DEC, effective_ts=lambda s: s)

    @pytest.mark.parametrize("seed", range(5))
    def test_adversarial_shuffle_never_leaks_future(self, seed: int) -> None:
        rng = random.Random(seed)
        stamps = [T_DEC + timedelta(minutes=rng.randint(-600, 600)) for _ in range(200)]
        out = filter_asof(stamps, t_decision_utc=T_DEC, effective_ts=lambda s: s)
        assert all(s <= T_DEC for s in out.records)
        assert len(out.records) + out.future_excluded == len(stamps)
        assert out.records == tuple(s for s in stamps if s <= T_DEC)
