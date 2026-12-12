"""SQLite: WAL, idempotência append-only, revisões A→B→A e transações."""

from __future__ import annotations

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from evquant.core_contracts.errors import ConfigurationError, StorageIntegrityError
from evquant.core_contracts.quality import QualityFlag
from evquant.ingestion_cache.sqlite_store import SCHEMA_VERSION, SqliteStore

T0 = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
KEY = "https://api.example/odds?markets=h2h"


def _count(store: SqliteStore, table: str) -> int:
    with store.transaction() as conn:
        return int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])


def test_wal_mode_is_active_and_persistent(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite"
    SqliteStore(path).close()
    raw = sqlite3.connect(path)
    try:
        assert raw.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
        assert raw.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION
    finally:
        raw.close()


@pytest.mark.parametrize("path", [":memory:", "file::memory:?cache=shared"])
def test_in_memory_database_rejected(path: str) -> None:
    with pytest.raises(ConfigurationError, match="WAL"):
        SqliteStore(path)


def test_newer_schema_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite"
    SqliteStore(path).close()
    raw = sqlite3.connect(path)
    raw.execute(f"PRAGMA user_version={SCHEMA_VERSION + 1}")
    raw.close()
    with pytest.raises(StorageIntegrityError, match="esquema"):
        SqliteStore(path)


def test_same_content_is_stored_once(store: SqliteStore) -> None:
    first = store.record_fetch(
        source="toa", request_key=KEY, body=b"[1]", http_status=200, fetched_at_utc=T0
    )
    second = store.record_fetch(
        source="toa",
        request_key=KEY,
        body=b"[1]",
        http_status=200,
        fetched_at_utc=T0 + timedelta(minutes=5),
    )
    assert first.inserted
    assert not second.inserted
    assert second.ingestion_seq_id == first.ingestion_seq_id
    assert second.fetch_id > first.fetch_id
    assert store.fetch_log_outcomes("toa", KEY) == ("stored", "duplicate")
    assert _count(store, "raw_snapshots") == 1
    # A linha do snapshot guarda a primeira observação; o fetch_log guarda cada uma.
    assert store.snapshot(first.ingestion_seq_id).fetched_at_utc == T0
    assert store.last_success_at("toa", KEY) == T0 + timedelta(minutes=5)


def test_same_body_on_other_request_is_a_new_snapshot(store: SqliteStore) -> None:
    a = store.record_fetch(
        source="toa", request_key=KEY, body=b"[]", http_status=200, fetched_at_utc=T0
    )
    b = store.record_fetch(
        source="toa", request_key=KEY + "&x=1", body=b"[]", http_status=200, fetched_at_utc=T0
    )
    c = store.record_fetch(
        source="oddspapi", request_key=KEY, body=b"[]", http_status=200, fetched_at_utc=T0
    )
    assert len({a.ingestion_seq_id, b.ingestion_seq_id, c.ingestion_seq_id}) == 3


def test_seq_ids_are_strictly_increasing(store: SqliteStore) -> None:
    seq = [
        store.record_fetch(
            source="toa",
            request_key=KEY,
            body=str(i).encode(),
            http_status=200,
            fetched_at_utc=T0 + timedelta(seconds=i),
        ).ingestion_seq_id
        for i in range(5)
    ]
    assert seq == sorted(seq)
    assert len(set(seq)) == 5


def test_revisions_track_a_b_a(store: SqliteStore) -> None:
    times = [T0, T0 + timedelta(minutes=1), T0 + timedelta(minutes=2), T0 + timedelta(minutes=3)]
    bodies = [b"A", b"A", b"B", b"A"]
    writes = [
        store.record_fetch(
            source="toa", request_key=KEY, body=body, http_status=200, fetched_at_utc=at
        )
        for body, at in zip(bodies, times, strict=True)
    ]
    revisions = store.revisions("toa", KEY)
    assert [r.snapshot_seq_id for r in revisions] == [
        writes[0].ingestion_seq_id,
        writes[2].ingestion_seq_id,
        writes[0].ingestion_seq_id,
    ]
    # Cada revisão tem o effective_ts da observação em que o conteúdo mudou.
    assert [r.effective_ts_utc for r in revisions] == [times[0], times[2], times[3]]
    assert _count(store, "raw_snapshots") == 2


def test_clock_skew_is_recorded(store: SqliteStore) -> None:
    ahead = T0 + timedelta(seconds=3)
    write = store.record_fetch(
        source="toa",
        request_key=KEY,
        body=b"x",
        http_status=200,
        fetched_at_utc=T0,
        source_ts_utc=ahead,
    )
    assert write.effective_ts_utc == ahead
    assert write.flags == frozenset({QualityFlag.CLOCK_SKEW})
    snap = store.snapshot(write.ingestion_seq_id)
    assert snap.source_ts_utc == ahead
    assert snap.flags == frozenset({QualityFlag.CLOCK_SKEW})
    assert snap.body == b"x"


@pytest.mark.parametrize(
    "statement",
    [
        "UPDATE raw_snapshots SET body = x'00'",
        "DELETE FROM raw_snapshots",
        "UPDATE fetch_log SET detail = 'x'",
        "DELETE FROM fetch_log",
    ],
)
def test_tables_are_append_only(store: SqliteStore, statement: str) -> None:
    store.record_fetch(source="toa", request_key=KEY, body=b"x", http_status=200, fetched_at_utc=T0)
    with pytest.raises(sqlite3.DatabaseError, match="append-only"), store.transaction() as conn:
        conn.execute(statement)
    assert _count(store, "raw_snapshots") == 1
    assert _count(store, "fetch_log") == 1


def test_failed_attempts_do_not_count_as_success(store: SqliteStore) -> None:
    store.record_attempt(
        source="toa",
        request_key=KEY,
        fetched_at_utc=T0,
        outcome="failed",
        flags=frozenset({QualityFlag.SOURCE_UNAVAILABLE}),
        http_status=503,
        detail="server_error",
    )
    assert store.last_success_at("toa", KEY) is None
    assert store.revisions("toa", KEY) == ()
    assert store.fetch_log_outcomes("toa", KEY) == ("failed",)


def test_observations_include_duplicates_and_cut_by_time(store: SqliteStore) -> None:
    for minutes, body in ((0, b"[1]"), (5, b"[1]"), (10, b"[2]")):
        store.record_fetch(
            source="toa",
            request_key=KEY,
            body=body,
            http_status=200,
            fetched_at_utc=T0 + timedelta(minutes=minutes),
        )
    store.record_attempt(
        source="toa",
        request_key=KEY,
        fetched_at_utc=T0 + timedelta(minutes=15),
        outcome="failed",
        flags=frozenset(),
        http_status=500,
        detail="server_error: 500",
    )
    seen = store.observations("toa", KEY)
    assert [o.fetched_at_utc for o in seen] == [T0 + timedelta(minutes=m) for m in (0, 5, 10)]
    assert seen[0].snapshot_seq_id == seen[1].snapshot_seq_id != seen[2].snapshot_seq_id
    assert [o.fetch_id for o in seen] == sorted(o.fetch_id for o in seen)
    until = store.observations("toa", KEY, until_utc=T0 + timedelta(minutes=5))
    assert len(until) == 2
    assert store.observations("toa", "outro") == ()
    attempt = store.last_attempt("toa", KEY)
    assert attempt is not None
    assert (attempt.outcome, attempt.http_status, attempt.detail) == (
        "failed",
        500,
        "server_error: 500",
    )
    assert store.last_attempt("toa", "outro") is None


def test_request_keys_by_exact_prefix(store: SqliteStore) -> None:
    keys = (
        "https://x/v4/sports/soccer_epl/odds/?markets=h2h",
        "https://x/v4/sports/soccer_epl/odds/?markets=h2h,totals",
        "https://x/v4/sports/soccerXepl/odds/?markets=h2h",  # '_' não é curinga
        "https://x/v4/sports/SOCCER_EPL/odds/?markets=h2h",  # maiúsculas não contam
        "https://x/v4/sports/soccer_epl/events/",
    )
    for key in keys:
        store.record_fetch(
            source="toa", request_key=key, body=key.encode(), http_status=200, fetched_at_utc=T0
        )
    found = store.request_keys("toa", "https://x/v4/sports/soccer_epl/odds/")
    assert found == keys[:2]
    assert store.request_keys("outra", "https://x/") == ()


class BoomError(RuntimeError):
    """Erro arbitrário a meio de uma transação."""


def _insert_then_fail(store: SqliteStore) -> None:
    with store.transaction() as conn:
        conn.execute(
            "INSERT INTO rate_buckets (source, tokens, updated_at_utc) VALUES ('x', 1, 'y')"
        )
        raise BoomError


def test_transaction_rolls_back_on_error(store: SqliteStore) -> None:
    with pytest.raises(BoomError):
        _insert_then_fail(store)
    assert _count(store, "rate_buckets") == 0


def test_nested_transactions_rejected(store: SqliteStore) -> None:
    with (
        pytest.raises(StorageIntegrityError, match="aninhadas"),
        store.transaction(),
        store.transaction(),
    ):
        pass


def test_unknown_snapshot(store: SqliteStore) -> None:
    with pytest.raises(KeyError):
        store.snapshot(42)


def test_data_survives_reopen(tmp_path: Path) -> None:
    path = tmp_path / "db.sqlite"
    with SqliteStore(path) as first:
        write = first.record_fetch(
            source="toa", request_key=KEY, body=b"persist", http_status=200, fetched_at_utc=T0
        )
    with SqliteStore(path) as second:
        assert second.snapshot(write.ingestion_seq_id).body == b"persist"
        again = second.record_fetch(
            source="toa", request_key=KEY, body=b"persist", http_status=200, fetched_at_utc=T0
        )
        assert not again.inserted
