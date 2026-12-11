"""TTL dinâmico por distância ao kickoff (fronteiras exatas)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from evquant.core_contracts.errors import ConfigurationError
from evquant.ingestion_cache.ttl_policy import TtlBand, TtlConfig, is_fresh, ttl_for

NOW = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
CFG = TtlConfig()
US = timedelta(microseconds=1)


@pytest.mark.parametrize(
    ("tau", "band", "ttl", "priority"),
    [
        (timedelta(hours=24) + US, TtlBand.LONG, CFG.long_ttl, 3),
        (timedelta(hours=24), TtlBand.INTERMEDIATE, CFG.mid_ttl, 2),
        (timedelta(hours=6) + US, TtlBand.INTERMEDIATE, CFG.mid_ttl, 2),
        (timedelta(hours=6), TtlBand.SHORT, CFG.short_ttl, 1),
        (timedelta(minutes=75) + US, TtlBand.SHORT, CFG.short_ttl, 1),
        (timedelta(minutes=75), TtlBand.LINEUP, CFG.lineup_ttl, 0),
        (US, TtlBand.LINEUP, CFG.lineup_ttl, 0),
        (timedelta(0), TtlBand.FROZEN, None, None),
        (-timedelta(hours=1), TtlBand.FROZEN, None, None),
    ],
)
def test_band_boundaries(
    tau: timedelta, band: TtlBand, ttl: timedelta | None, priority: int | None
) -> None:
    decision = ttl_for(NOW + tau, NOW, CFG)
    assert (decision.band, decision.ttl, decision.priority) == (band, ttl, priority)


def test_high_priority_flag() -> None:
    assert ttl_for(NOW + timedelta(minutes=30), NOW, CFG).high_priority
    assert ttl_for(NOW + timedelta(hours=3), NOW, CFG).high_priority
    assert not ttl_for(NOW + timedelta(hours=12), NOW, CFG).high_priority
    assert not ttl_for(NOW, NOW, CFG).high_priority


def test_is_fresh() -> None:
    ttl = timedelta(minutes=15)
    assert not is_fresh(None, NOW, ttl)
    assert is_fresh(NOW - timedelta(minutes=14), NOW, ttl)
    assert not is_fresh(NOW - timedelta(minutes=15), NOW, ttl)
    assert not is_fresh(NOW + timedelta(minutes=1), NOW, ttl)  # recolha "no futuro": refazer


@pytest.mark.parametrize(
    "kwargs",
    [
        {"lineup_ttl": timedelta(0)},
        {"short_ttl": timedelta(hours=2), "mid_ttl": timedelta(hours=1)},
        {"lineup_window": timedelta(hours=7)},
        {"short_horizon": timedelta(hours=30)},
    ],
)
def test_config_validation(kwargs: dict[str, timedelta]) -> None:
    with pytest.raises(ConfigurationError):
        TtlConfig(**kwargs)
