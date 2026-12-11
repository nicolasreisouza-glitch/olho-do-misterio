"""Testes de tempo UTC estrito e das invariantes causais."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta, timezone

import pytest
from pydantic import TypeAdapter, ValidationError

from evquant.core_contracts.errors import CausalityViolationError, NaiveDatetimeError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.timeutils import (
    UtcDatetime,
    backfill_effective_ts,
    effective_ts,
    ensure_utc,
    epoch_microseconds,
    from_db_text,
    require_closing_window,
    require_decision_window,
    timestamps_consistent,
    to_db_text,
)

T0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
LISBON_SUMMER = timezone(timedelta(hours=1))


class TestEnsureUtc:
    def test_naive_is_rejected(self) -> None:
        with pytest.raises(NaiveDatetimeError, match="naive"):
            ensure_utc(datetime(2026, 1, 1))

    def test_non_datetime_is_rejected(self) -> None:
        with pytest.raises(NaiveDatetimeError, match="esperado datetime"):
            ensure_utc("2026-01-01T00:00:00Z")  # type: ignore[arg-type]

    def test_offset_is_normalized_to_utc(self) -> None:
        local = datetime(2026, 7, 1, 21, 0, tzinfo=LISBON_SUMMER)
        out = ensure_utc(local)
        assert out == datetime(2026, 7, 1, 20, 0, tzinfo=UTC)
        assert out.utcoffset() == timedelta(0)

    def test_pydantic_type_rejects_naive_and_normalizes(self) -> None:
        adapter = TypeAdapter(UtcDatetime)
        with pytest.raises(ValidationError):
            adapter.validate_python(datetime(2026, 1, 1))
        parsed = adapter.validate_python("2026-07-01T21:00:00+01:00")
        assert parsed == datetime(2026, 7, 1, 20, 0, tzinfo=UTC)
        assert parsed.tzinfo is UTC


class TestEffectiveTs:
    def test_without_source_ts_is_fetched_at(self) -> None:
        out = effective_ts(T0)
        assert out.effective_ts_utc == T0
        assert out.flags == frozenset()

    def test_source_before_fetch_uses_fetch(self) -> None:
        out = effective_ts(T0, T0 - timedelta(minutes=3))
        assert out.effective_ts_utc == T0
        assert out.flags == frozenset()

    def test_equal_timestamps_have_no_skew(self) -> None:
        assert effective_ts(T0, T0).flags == frozenset()

    def test_source_ahead_uses_source_and_flags_clock_skew(self) -> None:
        ahead = T0 + timedelta(seconds=2)
        out = effective_ts(T0, ahead)
        assert out.effective_ts_utc == ahead
        assert out.flags == frozenset({QualityFlag.CLOCK_SKEW})

    def test_backfill_proxy_is_flagged(self) -> None:
        out = backfill_effective_ts(T0)
        assert out.effective_ts_utc == T0
        assert out.flags == frozenset({QualityFlag.BACKFILL_PROXY_TS})

    def test_naive_inputs_rejected(self) -> None:
        with pytest.raises(NaiveDatetimeError):
            effective_ts(datetime(2026, 1, 1))


class TestTimestampsConsistent:
    def test_valid_combination(self) -> None:
        assert (
            timestamps_consistent(
                source_ts_utc=T0 - timedelta(seconds=1),
                fetched_at_utc=T0,
                effective_ts_utc=T0,
                flags=(),
            )
            is None
        )

    def test_effective_earlier_than_rule_is_an_error(self) -> None:
        problem = timestamps_consistent(
            source_ts_utc=None,
            fetched_at_utc=T0,
            effective_ts_utc=T0 - timedelta(seconds=1),
            flags=(),
        )
        assert problem is not None
        assert "difere" in problem

    def test_missing_clock_skew_flag_is_an_error(self) -> None:
        ahead = T0 + timedelta(seconds=5)
        problem = timestamps_consistent(
            source_ts_utc=ahead, fetched_at_utc=T0, effective_ts_utc=ahead, flags=()
        )
        assert problem is not None
        assert "CLOCK_SKEW" in problem

    def test_spurious_clock_skew_flag_is_an_error(self) -> None:
        problem = timestamps_consistent(
            source_ts_utc=None,
            fetched_at_utc=T0,
            effective_ts_utc=T0,
            flags=(QualityFlag.CLOCK_SKEW,),
        )
        assert problem is not None

    def test_backfill_proxy_is_exempt(self) -> None:
        assert (
            timestamps_consistent(
                source_ts_utc=None,
                fetched_at_utc=T0,
                effective_ts_utc=T0 - timedelta(days=400),
                flags=(QualityFlag.BACKFILL_PROXY_TS,),
            )
            is None
        )


class TestCausalWindows:
    def test_decision_window_accepts_boundary(self) -> None:
        require_decision_window(
            effective_ts_utc=T0, t_decision_utc=T0, kickoff_utc=T0 + timedelta(microseconds=1)
        )

    def test_future_input_is_look_ahead(self) -> None:
        with pytest.raises(CausalityViolationError, match="look-ahead"):
            require_decision_window(
                effective_ts_utc=T0 + timedelta(microseconds=1),
                t_decision_utc=T0,
                kickoff_utc=T0 + timedelta(hours=1),
            )

    @pytest.mark.parametrize("delta", [timedelta(0), timedelta(minutes=1)])
    def test_decision_at_or_after_kickoff_is_rejected(self, delta: timedelta) -> None:
        with pytest.raises(CausalityViolationError, match="kickoff"):
            require_decision_window(
                effective_ts_utc=T0 - timedelta(hours=1),
                t_decision_utc=T0 + delta,
                kickoff_utc=T0,
            )

    def test_closing_after_kickoff_is_rejected(self) -> None:
        with pytest.raises(CausalityViolationError, match="closing_ts_utc"):
            require_closing_window(closing_ts_utc=T0 + timedelta(seconds=1), kickoff_utc=T0)

    def test_closing_at_kickoff_is_valid(self) -> None:
        require_closing_window(closing_ts_utc=T0, kickoff_utc=T0, t_execution_utc=T0)

    def test_closing_before_execution_is_rejected(self) -> None:
        with pytest.raises(CausalityViolationError, match="t_execution_utc"):
            require_closing_window(
                closing_ts_utc=T0 - timedelta(hours=2),
                kickoff_utc=T0,
                t_execution_utc=T0 - timedelta(hours=1),
            )

    def test_causality_error_is_not_a_value_error(self) -> None:
        # Garante que o pydantic nunca a converte num "dado mal formatado".
        assert not issubclass(CausalityViolationError, ValueError)


class TestDbText:
    def test_roundtrip_is_exact(self) -> None:
        value = datetime(2026, 3, 1, 12, 0, 0, 123456, tzinfo=UTC)
        text = to_db_text(value)
        assert text == "2026-03-01T12:00:00.123456Z"
        assert from_db_text(text) == value

    def test_fixed_width_sorts_chronologically(self) -> None:
        values = [
            datetime(2026, 1, 1, tzinfo=UTC),
            datetime(2026, 1, 1, 0, 0, 0, 1, tzinfo=UTC),
            datetime(2026, 1, 1, 0, 0, 1, tzinfo=UTC),
            datetime(2026, 1, 1, 9, 59, 59, 999999, tzinfo=UTC),
            datetime(2026, 1, 1, 10, tzinfo=UTC),
            datetime(2027, 1, 1, tzinfo=UTC),
        ]
        texts = [to_db_text(v) for v in reversed(values)]
        assert sorted(texts) == [to_db_text(v) for v in values]
        assert len({len(t) for t in texts}) == 1

    def test_offset_input_is_stored_in_utc(self) -> None:
        local = datetime(2026, 7, 1, 21, 0, tzinfo=LISBON_SUMMER)
        assert to_db_text(local) == "2026-07-01T20:00:00.000000Z"

    @pytest.mark.parametrize(
        "text", ["2026-03-01T12:00:00Z", "2026-03-01 12:00:00.000000Z", "garbage"]
    )
    def test_other_formats_rejected(self, text: str) -> None:
        with pytest.raises(ValueError, match="format"):
            from_db_text(text)

    def test_year_below_1000_rejected(self) -> None:
        with pytest.raises(NaiveDatetimeError):
            to_db_text(datetime(999, 1, 1, tzinfo=UTC))


class TestEpochMicroseconds:
    def test_epoch_is_zero(self) -> None:
        assert epoch_microseconds(datetime(1970, 1, 1, tzinfo=UTC)) == 0

    def test_exact_microseconds(self) -> None:
        value = datetime(2026, 3, 1, 12, 0, 0, 1, tzinfo=UTC)
        assert (
            epoch_microseconds(value) - epoch_microseconds(value - timedelta(microseconds=1)) == 1
        )

    def test_before_epoch_is_negative(self) -> None:
        assert epoch_microseconds(datetime(1969, 12, 31, 23, 59, 59, tzinfo=UTC)) == -1_000_000


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("2026-01-07T19:30:00Z", datetime(2026, 1, 7, 19, 30, tzinfo=UTC)),
        ("2026-01-07 19:30Z", datetime(2026, 1, 7, 19, 30, tzinfo=UTC)),
        ("2026-01-07t19:30:00.1234567z", datetime(2026, 1, 7, 19, 30, 0, 123456, tzinfo=UTC)),
        ("2026-01-07T19:30:00,5+01:00", datetime(2026, 1, 7, 18, 30, 0, 500000, tzinfo=UTC)),
        ("2026-01-07T19:30:00-0230", datetime(2026, 1, 7, 22, 0, tzinfo=UTC)),
    ],
)
def test_utc_datetime_accepts_iso_text(text: str, expected: datetime) -> None:
    assert TypeAdapter(UtcDatetime).validate_python(text) == expected


@pytest.mark.parametrize(
    "json_value",
    ["1767814200", "1767814200.5", '"1767814200"', '"2026-01-07"', '"2026/01/07 19:30Z"', "true"],
)
def test_utc_datetime_rejects_unix_numbers_and_non_iso_text(json_value: str) -> None:
    # O pydantic leria números (ou texto numérico) como Unix time: o contrato recusa-os.
    with pytest.raises(ValidationError, match="ISO 8601"):
        TypeAdapter(UtcDatetime).validate_json(json_value)


def test_utc_datetime_naive_text_keeps_naive_error() -> None:
    with pytest.raises(ValidationError, match="naive"):
        TypeAdapter(UtcDatetime).validate_python("2026-01-07T19:30:00")
