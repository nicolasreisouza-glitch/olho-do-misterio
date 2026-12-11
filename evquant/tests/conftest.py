"""Fixtures partilhadas: base SQLite temporária em WAL e relógio manual."""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest

from evquant.ingestion_cache.clock import ManualClock
from evquant.ingestion_cache.sqlite_store import SqliteStore


@pytest.fixture
def store(tmp_path: Path) -> Iterator[SqliteStore]:
    db = SqliteStore(tmp_path / "evquant.sqlite")
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def clock() -> ManualClock:
    return ManualClock(datetime(2026, 3, 1, 12, 0, tzinfo=UTC))
