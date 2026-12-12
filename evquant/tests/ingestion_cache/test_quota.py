"""Livro de quotas: decisão pura, reserva de alta prioridade, reconciliação e persistência."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from evquant.core_contracts.errors import ConfigurationError
from evquant.ingestion_cache.ports import QuotaObservation
from evquant.ingestion_cache.quota import (
    QuotaConfig,
    QuotaPeriod,
    SqliteQuotaLedger,
    decide_spend,
    effective_limit,
    period_key,
    rebased_used,
    reconcile_used,
)
from evquant.ingestion_cache.sqlite_store import SqliteStore

T0 = datetime(2026, 3, 31, 23, 59, tzinfo=UTC)
NEXT_MONTH = datetime(2026, 4, 1, 0, 0, tzinfo=UTC)


@pytest.mark.parametrize(
    ("limit", "reserve"),
    [(0, 0), (-1, 0), (10, 10), (10, -1), (True, 0)],
)
def test_config_validation(limit: int, reserve: int) -> None:
    with pytest.raises(ConfigurationError):
        QuotaConfig(limit=limit, period=QuotaPeriod.MONTH, reserve_high_priority=reserve)


def test_period_keys_are_utc() -> None:
    assert period_key(T0, QuotaPeriod.DAY) == "2026-03-31"
    assert period_key(T0, QuotaPeriod.MONTH) == "2026-03"
    assert period_key(NEXT_MONTH, QuotaPeriod.MONTH) == "2026-04"


def test_reserve_only_for_high_priority() -> None:
    low = decide_spend(used=8, limit=10, cost=1, reserve_high_priority=2, high_priority=False)
    high = decide_spend(used=8, limit=10, cost=1, reserve_high_priority=2, high_priority=True)
    assert not low.allowed
    assert low.reason == "reservado para alta prioridade"
    assert high.allowed
    exhausted = decide_spend(used=10, limit=10, cost=1, reserve_high_priority=0, high_priority=True)
    assert not exhausted.allowed
    assert exhausted.reason == "quota esgotada"


def test_zero_cost_always_allowed_and_negative_rejected() -> None:
    assert decide_spend(
        used=10, limit=10, cost=0, reserve_high_priority=0, high_priority=False
    ).allowed
    with pytest.raises(ValueError, match="cost"):
        decide_spend(used=0, limit=10, cost=-1, reserve_high_priority=0, high_priority=False)


def test_reconciliation_is_conservative() -> None:
    assert reconcile_used(5, QuotaObservation(used=7), 100) == 7
    assert reconcile_used(9, QuotaObservation(used=7), 100) == 9
    assert reconcile_used(5, QuotaObservation(remaining=80), 100) == 20
    assert effective_limit(QuotaConfig(limit=100, period=QuotaPeriod.MONTH), 50) == 50
    assert effective_limit(QuotaConfig(limit=100, period=QuotaPeriod.MONTH), 500) == 100


def test_spend_until_exhausted_then_new_period(store: SqliteStore) -> None:
    ledger = SqliteQuotaLedger(store, {"s": QuotaConfig(limit=3, period=QuotaPeriod.MONTH)})
    assert [ledger.try_spend("s", T0, 1).allowed for _ in range(4)] == [True, True, True, False]
    assert ledger.status("s", T0).remaining == 0
    assert ledger.try_spend("s", NEXT_MONTH, 1).allowed


def test_refused_spend_does_not_consume(store: SqliteStore) -> None:
    ledger = SqliteQuotaLedger(store, {"s": QuotaConfig(limit=3, period=QuotaPeriod.DAY)})
    assert not ledger.try_spend("s", T0, 5).allowed
    assert ledger.status("s", T0).used == 0


def test_observation_lowers_budget(store: SqliteStore) -> None:
    ledger = SqliteQuotaLedger(store, {"s": QuotaConfig(limit=100, period=QuotaPeriod.MONTH)})
    ledger.try_spend("s", T0, 1)
    used = ledger.observe("s", T0, QuotaObservation(remaining=5, used=45))
    status = ledger.status("s", T0)
    assert used == 45
    assert status.limit == 50  # limite inferido = used + remaining
    assert status.remaining == 5


def test_observation_never_reduces_local_usage(store: SqliteStore) -> None:
    ledger = SqliteQuotaLedger(store, {"s": QuotaConfig(limit=100, period=QuotaPeriod.MONTH)})
    for _ in range(10):
        ledger.try_spend("s", T0, 1)
    assert ledger.observe("s", T0, QuotaObservation(used=2)) == 10


def test_mark_exhausted_blocks_period(store: SqliteStore) -> None:
    ledger = SqliteQuotaLedger(
        store, {"s": QuotaConfig(limit=100, period=QuotaPeriod.MONTH, reserve_high_priority=10)}
    )
    ledger.mark_exhausted("s", T0)
    assert not ledger.try_spend("s", T0, 1, high_priority=True).allowed
    assert ledger.try_spend("s", NEXT_MONTH, 1).allowed


def test_state_persists_across_instances(store: SqliteStore) -> None:
    configs = {"s": QuotaConfig(limit=2, period=QuotaPeriod.DAY)}
    SqliteQuotaLedger(store, configs).try_spend("s", T0, 2)
    assert not SqliteQuotaLedger(store, configs).try_spend("s", T0, 1).allowed


def test_unknown_source_fails_closed(store: SqliteStore) -> None:
    with pytest.raises(ConfigurationError, match="quota"):
        SqliteQuotaLedger(store, {}).try_spend("x", T0, 1)


def test_rebased_used_trusts_the_source_and_keeps_the_larger_number() -> None:
    assert rebased_used(40, QuotaObservation(used=12), 500) == 12
    assert rebased_used(40, QuotaObservation(used=12, remaining=480), 500) == 20
    assert rebased_used(40, QuotaObservation(), 500) == 40
    assert rebased_used(0, QuotaObservation(remaining=600), 500) == 0


def test_probe_rebase_can_lower_usage_unlike_observe(store: SqliteStore) -> None:
    ledger = SqliteQuotaLedger(
        store, {"toa": QuotaConfig(limit=500, period=QuotaPeriod.MONTH, reserve_high_priority=50)}
    )
    for _ in range(30):
        assert ledger.try_spend("toa", T0, 1).allowed
    ledger.observe("toa", T0, QuotaObservation(used=5, remaining=495))
    assert ledger.status("toa", T0).used == 30  # observe nunca baixa
    assert ledger.rebase_from_probe("toa", T0, QuotaObservation(used=5, remaining=495)) == 5
    status = ledger.status("toa", T0)
    assert (status.used, status.limit) == (5, 500)
    # a fonte diz que o plano tem menos créditos do que o configurado: o limite baixa
    ledger.rebase_from_probe("toa", T0, QuotaObservation(used=10, remaining=90))
    assert (ledger.status("toa", T0).used, ledger.status("toa", T0).limit) == (10, 100)
