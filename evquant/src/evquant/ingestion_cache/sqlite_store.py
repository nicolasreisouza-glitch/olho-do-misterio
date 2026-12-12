"""Armazenamento SQLite em modo WAL (casca imperativa).

* ``raw_snapshots``: bytes brutos de cada resposta distinta, append-only e idempotente por
  ``UNIQUE(source, request_key, content_sha256)``. ``ingestion_seq_id`` é ``AUTOINCREMENT``:
  monotónico e nunca reutilizado. Os timestamps guardados são os da primeira observação.
* ``fetch_log``: uma linha por tentativa de recolha (guardada, duplicada, falhada, saltada),
  também append-only, com os timestamps *dessa* observação.
* ``rate_buckets``, ``quota_ledger``, ``breaker_state``: estado mutável dos controlos de
  acesso às fontes (atualizado só dentro de ``BEGIN IMMEDIATE``).

Revisões: o conteúdo pode voltar a um valor anterior (A → B → A). O snapshot de A existe uma
só vez, mas :meth:`SqliteStore.revisions` devolve três revisões, cada uma com o
``effective_ts_utc`` da observação em que o conteúdo mudou — é isso que o join as-of usa.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Final, Literal

from evquant.core_contracts.errors import ConfigurationError, StorageIntegrityError
from evquant.core_contracts.hashing import content_sha256
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.timeutils import effective_ts, from_db_text, to_db_text

SCHEMA_VERSION: Final = 1

_DDL: Final = """
CREATE TABLE IF NOT EXISTS raw_snapshots (
    ingestion_seq_id INTEGER PRIMARY KEY AUTOINCREMENT,
    source           TEXT NOT NULL,
    request_key      TEXT NOT NULL,
    content_sha256   TEXT NOT NULL CHECK (length(content_sha256) = 64),
    body             BLOB NOT NULL,
    http_status      INTEGER NOT NULL,
    source_ts_utc    TEXT,
    fetched_at_utc   TEXT NOT NULL,
    effective_ts_utc TEXT NOT NULL,
    flags            TEXT NOT NULL,
    UNIQUE (source, request_key, content_sha256)
);
CREATE TABLE IF NOT EXISTS fetch_log (
    fetch_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    source           TEXT NOT NULL,
    request_key      TEXT NOT NULL,
    fetched_at_utc   TEXT NOT NULL,
    outcome          TEXT NOT NULL
                     CHECK (outcome IN ('stored', 'duplicate', 'failed', 'skipped')),
    http_status      INTEGER,
    snapshot_seq_id  INTEGER REFERENCES raw_snapshots (ingestion_seq_id),
    source_ts_utc    TEXT,
    effective_ts_utc TEXT,
    flags            TEXT NOT NULL,
    detail           TEXT NOT NULL,
    CHECK ((outcome IN ('stored', 'duplicate')) = (snapshot_seq_id IS NOT NULL))
);
CREATE INDEX IF NOT EXISTS fetch_log_by_request ON fetch_log (source, request_key, fetch_id);
CREATE TRIGGER IF NOT EXISTS raw_snapshots_no_update BEFORE UPDATE ON raw_snapshots
BEGIN SELECT RAISE(ABORT, 'raw_snapshots é append-only'); END;
CREATE TRIGGER IF NOT EXISTS raw_snapshots_no_delete BEFORE DELETE ON raw_snapshots
BEGIN SELECT RAISE(ABORT, 'raw_snapshots é append-only'); END;
CREATE TRIGGER IF NOT EXISTS fetch_log_no_update BEFORE UPDATE ON fetch_log
BEGIN SELECT RAISE(ABORT, 'fetch_log é append-only'); END;
CREATE TRIGGER IF NOT EXISTS fetch_log_no_delete BEFORE DELETE ON fetch_log
BEGIN SELECT RAISE(ABORT, 'fetch_log é append-only'); END;
CREATE TABLE IF NOT EXISTS rate_buckets (
    source         TEXT PRIMARY KEY,
    tokens         REAL NOT NULL,
    updated_at_utc TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS quota_ledger (
    source         TEXT NOT NULL,
    period_key     TEXT NOT NULL,
    used           INTEGER NOT NULL CHECK (used >= 0),
    observed_limit INTEGER,
    updated_at_utc TEXT NOT NULL,
    PRIMARY KEY (source, period_key)
);
CREATE TABLE IF NOT EXISTS breaker_state (
    source               TEXT PRIMARY KEY,
    state                TEXT NOT NULL,
    consecutive_failures INTEGER NOT NULL,
    open_count           INTEGER NOT NULL,
    open_until_utc       TEXT,
    probes_in_flight     INTEGER NOT NULL,
    updated_at_utc       TEXT NOT NULL
);
"""


def _flags_text(flags: frozenset[QualityFlag]) -> str:
    return json.dumps(sorted(f.value for f in flags))


def _flags_from_text(text: str) -> frozenset[QualityFlag]:
    return frozenset(QualityFlag(v) for v in json.loads(text))


def _opt_ts(text: str | None) -> datetime | None:
    return None if text is None else from_db_text(text)


@dataclass(frozen=True, slots=True)
class SnapshotWrite:
    """Resultado de :meth:`SqliteStore.record_fetch`."""

    ingestion_seq_id: int
    fetch_id: int
    inserted: bool
    content_sha256: str
    effective_ts_utc: datetime
    flags: frozenset[QualityFlag]


@dataclass(frozen=True, slots=True)
class RawSnapshot:
    ingestion_seq_id: int
    source: str
    request_key: str
    content_sha256: str
    body: bytes
    http_status: int
    source_ts_utc: datetime | None
    fetched_at_utc: datetime
    effective_ts_utc: datetime
    flags: frozenset[QualityFlag]


@dataclass(frozen=True, slots=True)
class Revision:
    """Observação em que o conteúdo de um pedido mudou (ou a primeira observação)."""

    fetch_id: int
    snapshot_seq_id: int
    source: str
    request_key: str
    fetched_at_utc: datetime
    source_ts_utc: datetime | None
    effective_ts_utc: datetime
    flags: frozenset[QualityFlag]


@dataclass(frozen=True, slots=True)
class Observation:
    """Recolha bem-sucedida (guardada ou duplicada): o snapshot visto nesse instante."""

    fetch_id: int
    snapshot_seq_id: int
    request_key: str
    fetched_at_utc: datetime
    effective_ts_utc: datetime


@dataclass(frozen=True, slots=True)
class Attempt:
    """Última tentativa registada no ``fetch_log`` para um pedido."""

    fetch_id: int
    outcome: str
    fetched_at_utc: datetime
    http_status: int | None
    detail: str


class SqliteStore:
    """Ligação SQLite em WAL com transações ``BEGIN IMMEDIATE`` explícitas."""

    def __init__(self, path: str | Path, *, busy_timeout_ms: int = 5000) -> None:
        if str(path) == ":memory:" or str(path).startswith("file::memory:"):
            raise ConfigurationError("SQLite em memória não suporta WAL; usa um ficheiro")
        if busy_timeout_ms < 0:
            raise ConfigurationError("busy_timeout_ms tem de ser >= 0")
        self._path = Path(path)
        self._conn = sqlite3.connect(self._path, isolation_level=None)
        try:
            mode = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            if str(mode).lower() != "wal":
                raise StorageIntegrityError(f"não foi possível ativar WAL (modo={mode!r})")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.execute(f"PRAGMA busy_timeout={int(busy_timeout_ms)}")
            self._migrate()
        except BaseException:
            self._conn.close()
            raise

    # ------------------------------------------------------------------ ciclo de vida

    def _migrate(self) -> None:
        version = int(self._conn.execute("PRAGMA user_version").fetchone()[0])
        if version > SCHEMA_VERSION:
            raise StorageIntegrityError(
                f"base de dados com esquema {version} > suportado {SCHEMA_VERSION}"
            )
        with self.transaction() as conn:
            for statement in _DDL.split(";\n"):
                if statement.strip():
                    conn.execute(statement)
            conn.execute(f"PRAGMA user_version={SCHEMA_VERSION}")

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> SqliteStore:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    @property
    def path(self) -> Path:
        return self._path

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Transação de escrita exclusiva (``BEGIN IMMEDIATE``); rollback em qualquer exceção."""
        if self._conn.in_transaction:
            raise StorageIntegrityError("transações aninhadas não são suportadas")
        self._conn.execute("BEGIN IMMEDIATE")
        try:
            yield self._conn
            self._conn.execute("COMMIT")
        except BaseException:
            if self._conn.in_transaction:
                self._conn.execute("ROLLBACK")
            raise

    # ------------------------------------------------------------------ escrita

    def record_fetch(
        self,
        *,
        source: str,
        request_key: str,
        body: bytes,
        http_status: int,
        fetched_at_utc: datetime,
        source_ts_utc: datetime | None = None,
        detail: str = "",
    ) -> SnapshotWrite:
        """Guarda uma resposta válida: snapshot idempotente + linha no ``fetch_log``."""
        if not source or not request_key:
            raise ValueError("source e request_key são obrigatórios")
        digest = content_sha256(body)
        eff = effective_ts(fetched_at_utc, source_ts_utc)
        fetched_text = to_db_text(fetched_at_utc)
        source_text = None if source_ts_utc is None else to_db_text(source_ts_utc)
        eff_text = to_db_text(eff.effective_ts_utc)
        flags_text = _flags_text(eff.flags)
        with self.transaction() as conn:
            cur = conn.execute(
                "INSERT OR IGNORE INTO raw_snapshots (source, request_key, content_sha256, body, "
                "http_status, source_ts_utc, fetched_at_utc, effective_ts_utc, flags) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    source,
                    request_key,
                    digest,
                    bytes(body),
                    http_status,
                    source_text,
                    fetched_text,
                    eff_text,
                    flags_text,
                ),
            )
            inserted = cur.rowcount == 1
            row = conn.execute(
                "SELECT ingestion_seq_id FROM raw_snapshots "
                "WHERE source = ? AND request_key = ? AND content_sha256 = ?",
                (source, request_key, digest),
            ).fetchone()
            if row is None:
                raise StorageIntegrityError("snapshot desapareceu dentro da transação")
            seq_id = int(row[0])
            log = conn.execute(
                "INSERT INTO fetch_log (source, request_key, fetched_at_utc, outcome, http_status, "
                "snapshot_seq_id, source_ts_utc, effective_ts_utc, flags, detail) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    source,
                    request_key,
                    fetched_text,
                    "stored" if inserted else "duplicate",
                    http_status,
                    seq_id,
                    source_text,
                    eff_text,
                    flags_text,
                    detail,
                ),
            )
            fetch_id = log.lastrowid
        if fetch_id is None:
            raise StorageIntegrityError("fetch_log sem lastrowid")
        return SnapshotWrite(
            ingestion_seq_id=seq_id,
            fetch_id=int(fetch_id),
            inserted=inserted,
            content_sha256=digest,
            effective_ts_utc=eff.effective_ts_utc,
            flags=eff.flags,
        )

    def record_attempt(
        self,
        *,
        source: str,
        request_key: str,
        fetched_at_utc: datetime,
        outcome: Literal["failed", "skipped"],
        flags: frozenset[QualityFlag] = frozenset(),
        http_status: int | None = None,
        detail: str = "",
    ) -> int:
        """Regista uma tentativa sem snapshot (falha de rede/HTTP ou pedido não enviado)."""
        with self.transaction() as conn:
            cur = conn.execute(
                "INSERT INTO fetch_log (source, request_key, fetched_at_utc, outcome, http_status, "
                "snapshot_seq_id, source_ts_utc, effective_ts_utc, flags, detail) "
                "VALUES (?, ?, ?, ?, ?, NULL, NULL, NULL, ?, ?)",
                (
                    source,
                    request_key,
                    to_db_text(fetched_at_utc),
                    outcome,
                    http_status,
                    _flags_text(flags),
                    detail,
                ),
            )
            fetch_id = cur.lastrowid
        if fetch_id is None:
            raise StorageIntegrityError("fetch_log sem lastrowid")
        return int(fetch_id)

    # ------------------------------------------------------------------ leitura

    def snapshot(self, ingestion_seq_id: int) -> RawSnapshot:
        row = self._conn.execute(
            "SELECT ingestion_seq_id, source, request_key, content_sha256, body, http_status, "
            "source_ts_utc, fetched_at_utc, effective_ts_utc, flags "
            "FROM raw_snapshots WHERE ingestion_seq_id = ?",
            (ingestion_seq_id,),
        ).fetchone()
        if row is None:
            raise KeyError(f"snapshot {ingestion_seq_id} não existe")
        return RawSnapshot(
            ingestion_seq_id=int(row[0]),
            source=str(row[1]),
            request_key=str(row[2]),
            content_sha256=str(row[3]),
            body=bytes(row[4]),
            http_status=int(row[5]),
            source_ts_utc=_opt_ts(row[6]),
            fetched_at_utc=from_db_text(row[7]),
            effective_ts_utc=from_db_text(row[8]),
            flags=_flags_from_text(row[9]),
        )

    def revisions(self, source: str, request_key: str) -> tuple[Revision, ...]:
        """Observações em que o conteúdo mudou, por ordem de ``fetch_id``."""
        rows = self._conn.execute(
            "SELECT fetch_id, snapshot_seq_id, fetched_at_utc, source_ts_utc, effective_ts_utc, "
            "flags FROM fetch_log WHERE source = ? AND request_key = ? "
            "AND outcome IN ('stored', 'duplicate') ORDER BY fetch_id",
            (source, request_key),
        ).fetchall()
        out: list[Revision] = []
        previous: int | None = None
        for fetch_id, seq_id, fetched, src_ts, eff, flags in rows:
            if seq_id == previous:
                continue
            previous = int(seq_id)
            out.append(
                Revision(
                    fetch_id=int(fetch_id),
                    snapshot_seq_id=int(seq_id),
                    source=source,
                    request_key=request_key,
                    fetched_at_utc=from_db_text(fetched),
                    source_ts_utc=_opt_ts(src_ts),
                    effective_ts_utc=from_db_text(eff),
                    flags=_flags_from_text(flags),
                )
            )
        return tuple(out)

    def last_success_at(self, source: str, request_key: str) -> datetime | None:
        """Instante da última recolha bem-sucedida (para o TTL), ou ``None``."""
        row = self._conn.execute(
            "SELECT fetched_at_utc FROM fetch_log WHERE source = ? AND request_key = ? "
            "AND outcome IN ('stored', 'duplicate') ORDER BY fetch_id DESC LIMIT 1",
            (source, request_key),
        ).fetchone()
        return None if row is None else from_db_text(row[0])

    def observations(
        self, source: str, request_key: str, *, until_utc: datetime | None = None
    ) -> tuple[Observation, ...]:
        """Todas as recolhas bem-sucedidas (incluindo duplicadas), por ordem de ``fetch_id``.

        Ao contrário de :meth:`revisions`, uma resposta igual à anterior também conta: confirma
        que o conteúdo ainda era atual nesse instante. ``until_utc`` corta pelo ``fetched_at``."""
        rows = self._conn.execute(
            "SELECT fetch_id, snapshot_seq_id, fetched_at_utc, effective_ts_utc FROM fetch_log "
            "WHERE source = ? AND request_key = ? AND outcome IN ('stored', 'duplicate') "
            "ORDER BY fetch_id",
            (source, request_key),
        ).fetchall()
        out = [
            Observation(
                fetch_id=int(fetch_id),
                snapshot_seq_id=int(seq_id),
                request_key=request_key,
                fetched_at_utc=from_db_text(fetched),
                effective_ts_utc=from_db_text(eff),
            )
            for fetch_id, seq_id, fetched, eff in rows
        ]
        if until_utc is None:
            return tuple(out)
        return tuple(o for o in out if o.fetched_at_utc <= until_utc)

    def request_keys(self, source: str, url_prefix: str) -> tuple[str, ...]:
        """Pedidos distintos já tentados desta fonte cujo ``request_key`` começa por
        ``url_prefix`` (ex.: todas as variantes de parâmetros de um mesmo endpoint)."""
        escaped = url_prefix.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
        rows = self._conn.execute(
            "SELECT DISTINCT request_key FROM fetch_log WHERE source = ? "
            "AND request_key LIKE ? ESCAPE '\\' ORDER BY request_key",
            (source, escaped + "%"),
        ).fetchall()
        # LIKE ignora maiúsculas em ASCII: o filtro final é exato.
        return tuple(str(r[0]) for r in rows if str(r[0]).startswith(url_prefix))

    def last_attempt(self, source: str, request_key: str) -> Attempt | None:
        """Última linha do ``fetch_log`` deste pedido (qualquer resultado), ou ``None``."""
        row = self._conn.execute(
            "SELECT fetch_id, outcome, fetched_at_utc, http_status, detail FROM fetch_log "
            "WHERE source = ? AND request_key = ? ORDER BY fetch_id DESC LIMIT 1",
            (source, request_key),
        ).fetchone()
        if row is None:
            return None
        return Attempt(
            fetch_id=int(row[0]),
            outcome=str(row[1]),
            fetched_at_utc=from_db_text(row[2]),
            http_status=None if row[3] is None else int(row[3]),
            detail=str(row[4]),
        )

    def fetch_log_outcomes(self, source: str, request_key: str) -> tuple[str, ...]:
        rows = self._conn.execute(
            "SELECT outcome FROM fetch_log WHERE source = ? AND request_key = ? ORDER BY fetch_id",
            (source, request_key),
        ).fetchall()
        return tuple(str(r[0]) for r in rows)
