"""Circuit breaker: máquina de estados pura, jitter determinístico e persistência."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from evquant.core_contracts.errors import CircuitOpenError, ConfigurationError
from evquant.ingestion_cache.breaker import SqliteCircuitBreaker
from evquant.ingestion_cache.breaker_policy import (
    BreakerConfig,
    BreakerEvent,
    BreakerSnapshot,
    BreakerState,
    backoff_seconds,
    can_request,
    deterministic_jitter,
    next_state,
)
from evquant.ingestion_cache.sqlite_store import SqliteStore

T0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
CONFIG = BreakerConfig(
    failure_threshold=3, base_backoff_s=30, max_backoff_s=1800, jitter_max_frac=0.2
)


def step(
    snap: BreakerSnapshot,
    event: BreakerEvent,
    at: datetime,
    retry_after_s: float | None = None,
) -> BreakerSnapshot:
    return next_state(snap, event, at, source_id="s", config=CONFIG, retry_after_s=retry_after_s)


def opened(at: datetime = T0) -> BreakerSnapshot:
    snap = BreakerSnapshot()
    for _ in range(CONFIG.failure_threshold):
        snap = step(snap, BreakerEvent.FAILURE, at)
    return snap


@pytest.mark.parametrize(
    "kwargs",
    [
        {"failure_threshold": 0},
        {"base_backoff_s": 0},
        {"base_backoff_s": 10, "max_backoff_s": 5},
        {"jitter_max_frac": 1.0},
        {"jitter_max_frac": -0.1},
        {"half_open_max_probes": 0},
    ],
)
def test_config_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(ConfigurationError):
        BreakerConfig(**kwargs)  # type: ignore[arg-type]


def test_failures_below_threshold_keep_closed() -> None:
    snap = step(step(BreakerSnapshot(), BreakerEvent.FAILURE, T0), BreakerEvent.FAILURE, T0)
    assert snap.state is BreakerState.CLOSED
    assert snap.consecutive_failures == 2
    assert step(snap, BreakerEvent.SUCCESS, T0).consecutive_failures == 0


def test_threshold_opens_with_jittered_backoff() -> None:
    snap = opened()
    assert snap.state is BreakerState.OPEN
    assert snap.open_count == 1
    expected = timedelta(seconds=backoff_seconds("s", 0, CONFIG))
    assert snap.open_until_utc == T0 + expected
    assert timedelta(seconds=30) <= expected < timedelta(seconds=36)


def test_request_while_open_raises() -> None:
    snap = opened()
    assert not can_request(snap, T0 + timedelta(seconds=1), CONFIG)
    with pytest.raises(CircuitOpenError):
        step(snap, BreakerEvent.REQUEST, T0 + timedelta(seconds=1))


def test_half_open_probe_success_closes_and_resets() -> None:
    snap = opened()
    assert snap.open_until_utc is not None
    probe_at = snap.open_until_utc
    half = step(snap, BreakerEvent.REQUEST, probe_at)
    assert half.state is BreakerState.HALF_OPEN
    assert half.probes_in_flight == 1
    with pytest.raises(CircuitOpenError):
        step(half, BreakerEvent.REQUEST, probe_at)  # só 1 sonda
    closed = step(half, BreakerEvent.SUCCESS, probe_at)
    assert closed == BreakerSnapshot()


def test_half_open_failure_reopens_with_longer_backoff() -> None:
    snap = opened()
    assert snap.open_until_utc is not None
    probe_at = snap.open_until_utc
    reopened = step(step(snap, BreakerEvent.REQUEST, probe_at), BreakerEvent.FAILURE, probe_at)
    assert reopened.state is BreakerState.OPEN
    assert reopened.open_count == 2
    assert reopened.open_until_utc == probe_at + timedelta(seconds=backoff_seconds("s", 1, CONFIG))
    assert backoff_seconds("s", 1, CONFIG) > backoff_seconds("s", 0, CONFIG)


def test_rate_limited_opens_immediately_and_honours_retry_after() -> None:
    snap = step(BreakerSnapshot(), BreakerEvent.RATE_LIMITED, T0, retry_after_s=600)
    assert snap.state is BreakerState.OPEN
    assert snap.open_until_utc == T0 + timedelta(seconds=600)
    short = step(BreakerSnapshot(), BreakerEvent.RATE_LIMITED, T0, retry_after_s=0.4)
    assert short.open_until_utc == T0 + timedelta(seconds=backoff_seconds("s", 0, CONFIG))


def test_late_events_while_open_are_ignored_but_rate_limit_extends() -> None:
    snap = opened()
    assert step(snap, BreakerEvent.SUCCESS, T0) == snap
    assert step(snap, BreakerEvent.FAILURE, T0) == snap
    extended = step(snap, BreakerEvent.RATE_LIMITED, T0, retry_after_s=3600)
    assert extended.open_until_utc == T0 + timedelta(hours=1)
    assert extended.open_count == snap.open_count


def test_jitter_is_deterministic_bounded_and_source_specific() -> None:
    values = {deterministic_jitter(f"src{i}", 0, 0.2) for i in range(50)}
    assert all(0.0 <= v < 0.2 for v in values)
    assert len(values) == 50
    assert deterministic_jitter("a", 3, 0.2) == deterministic_jitter("a", 3, 0.2)
    assert deterministic_jitter("a", 3, 0.0) == 0.0


def test_backoff_is_capped() -> None:
    assert backoff_seconds("s", 60, CONFIG) <= CONFIG.max_backoff_s * (1 + CONFIG.jitter_max_frac)
    assert backoff_seconds("s", 60, CONFIG) >= CONFIG.max_backoff_s
    with pytest.raises(ValueError, match="k"):
        backoff_seconds("s", -1, CONFIG)


class TestSqliteBreaker:
    def test_full_cycle_is_persisted(self, store: SqliteStore) -> None:
        breaker = SqliteCircuitBreaker(store, {"s": CONFIG})
        for _ in range(3):
            assert breaker.acquire("s", T0)
            breaker.record("s", BreakerEvent.FAILURE, T0)
        reloaded = SqliteCircuitBreaker(store, {"s": CONFIG})
        snap = reloaded.snapshot("s")
        assert snap.state is BreakerState.OPEN
        assert not reloaded.acquire("s", T0 + timedelta(seconds=1))
        assert snap.open_until_utc is not None
        assert reloaded.acquire("s", snap.open_until_utc)
        assert reloaded.snapshot("s").state is BreakerState.HALF_OPEN
        reloaded.record("s", BreakerEvent.SUCCESS, snap.open_until_utc)
        assert reloaded.snapshot("s") == BreakerSnapshot()

    def test_would_allow_has_no_side_effects(self, store: SqliteStore) -> None:
        breaker = SqliteCircuitBreaker(store, {"s": CONFIG})
        breaker.record("s", BreakerEvent.RATE_LIMITED, T0, retry_after_s=10)
        later = T0 + timedelta(seconds=40)
        assert breaker.would_allow("s", later)
        assert breaker.snapshot("s").state is BreakerState.OPEN  # nada mudou

    def test_request_event_must_use_acquire(self, store: SqliteStore) -> None:
        with pytest.raises(ValueError, match="acquire"):
            SqliteCircuitBreaker(store, {"s": CONFIG}).record("s", BreakerEvent.REQUEST, T0)

    def test_unknown_source_fails_closed(self, store: SqliteStore) -> None:
        with pytest.raises(ConfigurationError, match="breaker"):
            SqliteCircuitBreaker(store, {}).acquire("x", T0)
