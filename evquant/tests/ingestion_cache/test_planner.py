"""Planeador de recolhas: TTL, prioridade, orçamento, breaker e determinismo."""

from __future__ import annotations

import random
from datetime import UTC, datetime, timedelta

import pytest

from evquant.core_contracts.errors import ConfigurationError
from evquant.ingestion_cache.planner import (
    FetchTarget,
    PlannedFetch,
    SkipReason,
    SourceBudget,
    plan_fetches,
)
from evquant.ingestion_cache.ttl_policy import TtlBand, TtlConfig

NOW = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
CFG = TtlConfig()


def target(key: str, hours: float, last_min: float | None = None, source: str = "s") -> FetchTarget:
    last = None if last_min is None else NOW - timedelta(minutes=last_min)
    return FetchTarget(source, key, NOW + timedelta(hours=hours), last)


def keys(selected: tuple[PlannedFetch, ...]) -> list[str]:
    return [item.target.request_key for item in selected]


def test_frozen_and_fresh_are_skipped() -> None:
    plan = plan_fetches(
        [target("started", -0.1), target("fresh", 3, last_min=5), target("due", 3, last_min=20)],
        NOW,
        ttl_config=CFG,
        budgets={"s": SourceBudget(remaining=10)},
    )
    assert keys(plan.selected) == ["due"]
    reasons = {s.target.request_key: s.reason for s in plan.skipped}
    assert reasons == {"started": SkipReason.FROZEN, "fresh": SkipReason.FRESH}


def test_priority_order_then_never_fetched_then_overdue() -> None:
    plan = plan_fetches(
        [
            target("long", 48),
            target("mid", 12),
            target("short_overdue_little", 3, last_min=16),
            target("short_overdue_lot", 3, last_min=200),
            target("short_never", 4),
            target("lineup", 1),
        ],
        NOW,
        ttl_config=CFG,
        budgets={"s": SourceBudget(remaining=10)},
    )
    assert keys(plan.selected) == [
        "lineup",
        "short_never",
        "short_overdue_lot",
        "short_overdue_little",
        "mid",
        "long",
    ]
    assert plan.selected[0].band is TtlBand.LINEUP
    assert plan.selected[0].high_priority
    assert not plan.selected[-1].high_priority


def test_reserve_is_kept_for_high_priority() -> None:
    plan = plan_fetches(
        [target("long_a", 48), target("long_b", 30), target("lineup", 1)],
        NOW,
        ttl_config=CFG,
        budgets={"s": SourceBudget(remaining=3, reserve_high_priority=1)},
    )
    assert keys(plan.selected) == ["lineup", "long_b"]
    assert [(s.target.request_key, s.reason) for s in plan.skipped] == [
        ("long_a", SkipReason.BUDGET)
    ]


def test_circuit_open_and_max_requests() -> None:
    plan = plan_fetches(
        [target("a", 3, source="down"), target("b", 3), target("c", 4)],
        NOW,
        ttl_config=CFG,
        budgets={
            "down": SourceBudget(remaining=10, breaker_allows=False),
            "s": SourceBudget(remaining=10),
        },
        max_requests=1,
    )
    assert keys(plan.selected) == ["b"]
    reasons = {s.target.request_key: s.reason for s in plan.skipped}
    assert reasons == {"a": SkipReason.CIRCUIT_OPEN, "c": SkipReason.BUDGET}


def test_cost_counts_against_budget() -> None:
    expensive = FetchTarget("s", "big", NOW + timedelta(hours=3), None, cost=3)
    plan = plan_fetches(
        [expensive, target("small", 4)],
        NOW,
        ttl_config=CFG,
        budgets={"s": SourceBudget(remaining=3)},
    )
    assert keys(plan.selected) == ["big"]


def test_order_is_independent_of_input_order() -> None:
    targets = [target(f"k{i}", hours=1 + (i % 7) * 5, last_min=(i * 37) % 400) for i in range(40)]
    reference = plan_fetches(
        targets, NOW, ttl_config=CFG, budgets={"s": SourceBudget(remaining=15)}
    )
    shuffled = list(targets)
    random.Random(7).shuffle(shuffled)
    again = plan_fetches(shuffled, NOW, ttl_config=CFG, budgets={"s": SourceBudget(remaining=15)})
    assert keys(again.selected) == keys(reference.selected)


def test_invalid_inputs() -> None:
    with pytest.raises(ValueError, match="repetidos"):
        plan_fetches(
            [target("a", 3), target("a", 4)],
            NOW,
            ttl_config=CFG,
            budgets={"s": SourceBudget(remaining=1)},
        )
    with pytest.raises(ConfigurationError, match="orçamento"):
        plan_fetches([target("a", 3)], NOW, ttl_config=CFG, budgets={})
    with pytest.raises(ValueError, match="cost"):
        FetchTarget("s", "a", NOW, None, cost=0)
    with pytest.raises(ValueError, match="max_requests"):
        plan_fetches([], NOW, ttl_config=CFG, budgets={}, max_requests=-1)
