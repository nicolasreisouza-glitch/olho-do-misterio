"""Circuit breaker persistido em SQLite (casca imperativa sobre ``breaker_policy``)."""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from datetime import datetime

from evquant.core_contracts.errors import ConfigurationError
from evquant.core_contracts.timeutils import from_db_text, to_db_text
from evquant.ingestion_cache.breaker_policy import (
    BreakerConfig,
    BreakerEvent,
    BreakerSnapshot,
    BreakerState,
    can_request,
    next_state,
)
from evquant.ingestion_cache.sqlite_store import SqliteStore


def _read(conn: sqlite3.Connection, source: str) -> BreakerSnapshot:
    row = conn.execute(
        "SELECT state, consecutive_failures, open_count, open_until_utc, probes_in_flight "
        "FROM breaker_state WHERE source = ?",
        (source,),
    ).fetchone()
    if row is None:
        return BreakerSnapshot()
    return BreakerSnapshot(
        state=BreakerState(row[0]),
        consecutive_failures=int(row[1]),
        open_count=int(row[2]),
        open_until_utc=None if row[3] is None else from_db_text(row[3]),
        probes_in_flight=int(row[4]),
    )


def _write(
    conn: sqlite3.Connection, source: str, snapshot: BreakerSnapshot, now_utc: datetime
) -> None:
    conn.execute(
        "INSERT INTO breaker_state (source, state, consecutive_failures, open_count, "
        "open_until_utc, probes_in_flight, updated_at_utc) VALUES (?, ?, ?, ?, ?, ?, ?) "
        "ON CONFLICT (source) DO UPDATE SET state = excluded.state, "
        "consecutive_failures = excluded.consecutive_failures, open_count = excluded.open_count, "
        "open_until_utc = excluded.open_until_utc, probes_in_flight = excluded.probes_in_flight, "
        "updated_at_utc = excluded.updated_at_utc",
        (
            source,
            snapshot.state.value,
            snapshot.consecutive_failures,
            snapshot.open_count,
            None if snapshot.open_until_utc is None else to_db_text(snapshot.open_until_utc),
            snapshot.probes_in_flight,
            to_db_text(now_utc),
        ),
    )


class SqliteCircuitBreaker:
    """Um breaker por fonte; fonte sem configuração é recusada (fail-closed)."""

    def __init__(self, store: SqliteStore, configs: Mapping[str, BreakerConfig]) -> None:
        self._store = store
        self._configs = dict(configs)

    def _config(self, source: str) -> BreakerConfig:
        try:
            return self._configs[source]
        except KeyError:
            raise ConfigurationError(f"fonte sem circuit breaker configurado: {source!r}") from None

    def snapshot(self, source: str) -> BreakerSnapshot:
        self._config(source)
        with self._store.transaction() as conn:
            return _read(conn, source)

    def would_allow(self, source: str, now_utc: datetime) -> bool:
        """Consulta sem efeitos (para o planeador)."""
        config = self._config(source)
        return can_request(self.snapshot(source), now_utc, config)

    def acquire(self, source: str, now_utc: datetime) -> bool:
        """Regista o pedido se o breaker o permitir; ``False`` se estiver a recusar."""
        config = self._config(source)
        with self._store.transaction() as conn:
            current = _read(conn, source)
            if not can_request(current, now_utc, config):
                return False
            updated = next_state(
                current, BreakerEvent.REQUEST, now_utc, source_id=source, config=config
            )
            _write(conn, source, updated, now_utc)
        return True

    def record(
        self,
        source: str,
        event: BreakerEvent,
        now_utc: datetime,
        *,
        retry_after_s: float | None = None,
    ) -> BreakerSnapshot:
        """Aplica o resultado de um pedido (SUCCESS, FAILURE ou RATE_LIMITED)."""
        if event is BreakerEvent.REQUEST:
            raise ValueError("usa acquire() para registar pedidos")
        config = self._config(source)
        with self._store.transaction() as conn:
            updated = next_state(
                _read(conn, source),
                event,
                now_utc,
                source_id=source,
                config=config,
                retry_after_s=retry_after_s,
            )
            _write(conn, source, updated, now_utc)
        return updated
