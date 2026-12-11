"""Token bucket: política pura e persistência."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from evquant.core_contracts.errors import ConfigurationError
from evquant.ingestion_cache.rate_limiter import (
    BucketConfig,
    BucketState,
    SqliteRateLimiter,
    acquire,
    refill,
)
from evquant.ingestion_cache.sqlite_store import SqliteStore

T0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
ONE_PER_SECOND = BucketConfig(capacity=1, refill_per_second=1.0)


@pytest.mark.parametrize(
    ("capacity", "refill_rate"),
    [(0, 1.0), (1, 0.0), (-1, 1.0), (float("inf"), 1.0), (1, float("nan"))],
)
def test_config_validation(capacity: float, refill_rate: float) -> None:
    with pytest.raises(ConfigurationError):
        BucketConfig(capacity=capacity, refill_per_second=refill_rate)


def test_new_bucket_starts_full() -> None:
    config = BucketConfig(capacity=3, refill_per_second=1.0)
    decision = acquire(None, T0, 1.0, config)
    assert decision.allowed
    assert decision.state.tokens == 2.0


def test_empty_bucket_reports_exact_wait() -> None:
    config = BucketConfig(capacity=2, refill_per_second=0.5)
    state = BucketState(tokens=0.5, updated_at_utc=T0)
    decision = acquire(state, T0, 1.0, config)
    assert not decision.allowed
    assert decision.retry_after_s == pytest.approx(1.0)
    assert decision.state == state


def test_refill_is_capped_and_ignores_backwards_time() -> None:
    config = BucketConfig(capacity=2, refill_per_second=1.0)
    state = BucketState(tokens=0.0, updated_at_utc=T0)
    assert refill(state, T0 + timedelta(seconds=10), config).tokens == 2.0
    assert refill(state, T0 - timedelta(seconds=10), config) == state


def test_invalid_costs() -> None:
    with pytest.raises(ValueError, match="cost"):
        acquire(None, T0, 0.0, ONE_PER_SECOND)
    with pytest.raises(ConfigurationError, match="capacidade"):
        acquire(None, T0, 2.0, ONE_PER_SECOND)


def test_one_call_per_second_pattern(store: SqliteStore) -> None:
    limiter = SqliteRateLimiter(store, {"oddspapi": ONE_PER_SECOND})
    assert limiter.try_acquire("oddspapi", T0).allowed
    blocked = limiter.try_acquire("oddspapi", T0 + timedelta(milliseconds=500))
    assert not blocked.allowed
    assert blocked.retry_after_s == pytest.approx(0.5)
    assert limiter.try_acquire("oddspapi", T0 + timedelta(seconds=1)).allowed


def test_state_is_persisted_across_instances(store: SqliteStore) -> None:
    SqliteRateLimiter(store, {"s": ONE_PER_SECOND}).try_acquire("s", T0)
    other = SqliteRateLimiter(store, {"s": ONE_PER_SECOND})
    assert not other.try_acquire("s", T0 + timedelta(milliseconds=100)).allowed


def test_sources_are_independent(store: SqliteStore) -> None:
    limiter = SqliteRateLimiter(store, {"a": ONE_PER_SECOND, "b": ONE_PER_SECOND})
    assert limiter.try_acquire("a", T0).allowed
    assert limiter.try_acquire("b", T0).allowed
    assert not limiter.try_acquire("a", T0).allowed


def test_unknown_source_fails_closed(store: SqliteStore) -> None:
    with pytest.raises(ConfigurationError, match="rate limit"):
        SqliteRateLimiter(store, {}).try_acquire("x", T0)
