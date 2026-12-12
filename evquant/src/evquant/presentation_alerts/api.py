"""API HTTP da Mesa (imperative shell): ``GET /v1/feed``, ``POST /v1/executions`` e a app.

* ``GET /v1/feed`` — devolve o ``mesa-feed/1`` ou ``/2`` atual (JSON canónico). O ficheiro é
  relido e validado em cada pedido; um feed inválido ou com look-ahead nunca é servido (503).
* ``POST /v1/executions`` — regista uma execução feita na Mesa. Fail-closed:
  ``feed_generated_at <= t_decision <= t_execution < kickoff``, ``t_execution`` não pode estar
  mais de ``max_client_skew`` à frente do relógio do servidor (dentro da tolerância fica a flag
  ``CLOCK_SKEW``) e o jogo/mercado/linha tem de existir no feed atual com o mesmo kickoff.
  Idempotente por ``execution_id``: o mesmo corpo devolve 200 ``duplicate``; um corpo diferente
  com o mesmo id devolve 409. A tabela é append-only (triggers SQLite).
* ``GET /v1/status`` — o ``mesa-status/1`` gravado pelo orquestrador (quotas, último ciclo,
  equipas sem alias, chaves configuradas sim/não — nunca os valores); 404 sem ficheiro.
* ``/`` e ``/quant.js`` — a app ``app/`` na mesma origem (lista fechada de ficheiros, nada
  mais do diretório é servido) e ``/examples/<nome>`` para os feeds de exemplo.

Segurança: a API não recebe nem devolve chaves de fontes; corre por omissão em 127.0.0.1.
"""

from __future__ import annotations

import argparse
import sqlite3
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Annotated, Final, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from evquant.core_contracts.errors import (
    CausalityViolationError,
    FeedFormatError,
    StorageIntegrityError,
)
from evquant.core_contracts.hashing import canonical_json, content_sha256
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import (
    ConfigHash,
    DecimalOdds,
    FeedMarket,
    MarketKey,
    MarketKind,
    MesaFeed,
    NonEmptyStr,
    OpenProbability,
    ProbabilitySource,
)
from evquant.core_contracts.timeutils import Clock, UtcDatetime, to_db_text
from evquant.presentation_alerts.feed import feed_to_json, read_feed_json
from evquant.presentation_alerts.status import MesaStatus, read_status_json, status_to_json

APP_FILES: Final = {"/": "index.html", "/quant.js": "quant.js"}
EXAMPLE_SUFFIXES: Final = (".json", ".csv")
DEFAULT_MAX_CLIENT_SKEW: Final = timedelta(seconds=120)
_SECURITY_HEADERS: Final = {
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cache-Control": "no-store",
}


class ExecutionIn(BaseModel):
    """Corpo de ``POST /v1/executions`` (o que a Mesa envia ao registar uma aposta do feed)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    execution_id: Annotated[str, StringConstraints(pattern=r"^[A-Za-z0-9_.:-]{1,128}$")]
    feed_config_hash: ConfigHash
    feed_generated_at_utc: UtcDatetime
    match_id: NonEmptyStr
    market: MarketKind
    line: float | None = None
    outcome_index: Annotated[int, Field(ge=0, strict=True)]
    book: NonEmptyStr
    odds_exec: DecimalOdds
    stake_eur: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]
    stake_pct: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
    p_used: OpenProbability
    p_source: ProbabilitySource
    t_decision_utc: UtcDatetime
    t_execution_utc: UtcDatetime
    kickoff_utc: UtcDatetime


class ExecutionOut(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    execution_id: str
    status: Literal["recorded", "duplicate"]
    flags: tuple[QualityFlag, ...]
    received_at_utc: str


@dataclass(frozen=True, slots=True)
class StoredExecution:
    execution_id: str
    payload_sha256: str
    received_at_utc: str
    flags: tuple[QualityFlag, ...]


_SCHEMA: Final = """
CREATE TABLE IF NOT EXISTS executions (
    execution_id    TEXT PRIMARY KEY,
    payload_json    TEXT NOT NULL,
    payload_sha256  TEXT NOT NULL,
    received_at_utc TEXT NOT NULL,
    flags           TEXT NOT NULL
);
CREATE TRIGGER IF NOT EXISTS executions_no_update BEFORE UPDATE ON executions
BEGIN SELECT RAISE(ABORT, 'executions é append-only'); END;
CREATE TRIGGER IF NOT EXISTS executions_no_delete BEFORE DELETE ON executions
BEGIN SELECT RAISE(ABORT, 'executions é append-only'); END;
"""


class ExecutionLog:
    """Registo SQLite append-only e idempotente das execuções recebidas."""

    def __init__(self, path: Path | str) -> None:
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        if str(path) != ":memory:":
            mode = self._conn.execute("PRAGMA journal_mode=WAL").fetchone()[0]
            if str(mode).lower() != "wal":
                raise StorageIntegrityError(f"WAL indisponível (journal_mode={mode})")
        self._conn.executescript(_SCHEMA)

    def close(self) -> None:
        self._conn.close()

    def record(
        self, payload: ExecutionIn, *, received_at_utc: str, flags: tuple[QualityFlag, ...]
    ) -> tuple[StoredExecution, bool]:
        """Grava (ou reencontra) a execução; devolve ``(registo, novo?)``.

        Levanta :class:`StorageIntegrityError` se o id já existir com outro conteúdo.
        """
        body = canonical_json(payload)
        digest = content_sha256(body.encode("utf-8"))
        flag_text = ",".join(f.value for f in flags)
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT payload_sha256, received_at_utc, flags FROM executions "
                    "WHERE execution_id = ?",
                    (payload.execution_id,),
                ).fetchone()
                if row is None:
                    self._conn.execute(
                        "INSERT INTO executions VALUES (?, ?, ?, ?, ?)",
                        (payload.execution_id, body, digest, received_at_utc, flag_text),
                    )
                self._conn.execute("COMMIT")
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
        if row is None:
            return StoredExecution(payload.execution_id, digest, received_at_utc, flags), True
        stored_digest, stored_at, stored_flags = (str(v) for v in row)
        if stored_digest != digest:
            raise StorageIntegrityError(
                f"execution_id {payload.execution_id!r} já registado com outro conteúdo"
            )
        parsed = tuple(QualityFlag(f) for f in stored_flags.split(",") if f)
        return StoredExecution(payload.execution_id, stored_digest, stored_at, parsed), False

    def count(self) -> int:
        with self._lock:
            (n,) = self._conn.execute("SELECT COUNT(*) FROM executions").fetchone()
        return int(n)


FeedSource = Callable[[], MesaFeed]


def file_feed_source(path: Path) -> FeedSource:
    """Lê e valida o feed do disco em cada chamada (sempre o mais recente, nunca em cache)."""

    def load() -> MesaFeed:
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as exc:
            raise FeedFormatError(f"feed indisponível: {exc.strerror}") from None
        return read_feed_json(text)

    return load


StatusSource = Callable[[], MesaStatus | None]


def file_status_source(path: Path | None) -> StatusSource:
    """``None`` se não houver ficheiro (o orquestrador ainda não correu); inválido levanta."""

    def load() -> MesaStatus | None:
        if path is None:
            return None
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            return None
        except OSError as exc:
            raise FeedFormatError(f"estado indisponível: {exc.strerror}") from None
        return read_status_json(text)

    return load


def _find_market(feed: MesaFeed, body: ExecutionIn) -> FeedMarket:
    key = MarketKey(kind=body.market, line=body.line)
    for match in feed.matches:
        if match.match_id != body.match_id:
            continue
        if match.kickoff_utc != body.kickoff_utc:
            raise ValueError("kickoff_utc diferente do feed atual")
        for market in match.markets:
            if market.key == key:
                if body.outcome_index >= len(market.outcomes):
                    raise ValueError(f"outcome_index fora de {market.outcomes}")
                return market
        raise LookupError(f"mercado {key.kind.value} {key.line} não está no feed atual")
    raise LookupError(f"jogo {body.match_id} não está no feed atual")


def _check_times(body: ExecutionIn) -> None:
    if body.feed_generated_at_utc > body.t_decision_utc:
        raise CausalityViolationError("t_decision_utc anterior à geração do feed usado")
    if body.t_execution_utc < body.t_decision_utc:
        raise CausalityViolationError("t_execution_utc anterior a t_decision_utc")
    if body.t_execution_utc >= body.kickoff_utc:
        raise CausalityViolationError("t_execution_utc não é anterior ao kickoff")


def _with_headers(response: Response) -> Response:
    for name, value in _SECURITY_HEADERS.items():
        response.headers[name] = value
    return response


def create_app(
    *,
    feed_source: FeedSource,
    log: ExecutionLog,
    clock: Clock,
    app_dir: Path,
    max_client_skew: timedelta = DEFAULT_MAX_CLIENT_SKEW,
    status_source: StatusSource | None = None,
) -> FastAPI:
    """Fábrica da aplicação (dependências injetadas: feed, registo, relógio e diretório da app)."""
    if max_client_skew < timedelta(0):
        raise ValueError("max_client_skew tem de ser >= 0")
    app = FastAPI(title="evquant — Mesa de valor +EV", docs_url=None, redoc_url=None)
    examples = app_dir / "examples"

    @app.get("/v1/feed")
    def get_feed() -> Response:
        try:
            feed = feed_source()
        except (FeedFormatError, CausalityViolationError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None
        return _with_headers(Response(feed_to_json(feed), media_type="application/json"))

    @app.get("/v1/status")
    def get_status() -> Response:
        try:
            status = status_source() if status_source is not None else None
        except FeedFormatError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None
        if status is None:
            raise HTTPException(
                status_code=404, detail="sem estado: corre o orquestrador (run ou status)"
            )
        return _with_headers(Response(status_to_json(status), media_type="application/json"))

    @app.post("/v1/executions")
    def post_execution(body: ExecutionIn) -> Response:
        now = clock.now_utc()
        try:
            _check_times(body)
        except CausalityViolationError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        if body.t_execution_utc > now + max_client_skew:
            raise HTTPException(status_code=422, detail="t_execution_utc no futuro do servidor")
        flags = (QualityFlag.CLOCK_SKEW,) if body.t_execution_utc > now else ()
        try:
            _find_market(feed_source(), body)
        except (FeedFormatError, CausalityViolationError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None
        except LookupError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None
        try:
            stored, created = log.record(body, received_at_utc=to_db_text(now), flags=flags)
        except StorageIntegrityError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from None
        out = ExecutionOut(
            execution_id=stored.execution_id,
            status="recorded" if created else "duplicate",
            flags=stored.flags,
            received_at_utc=stored.received_at_utc,
        )
        response = JSONResponse(out.model_dump(mode="json"), status_code=201 if created else 200)
        return _with_headers(response)

    def serve(name: str, media_type: str) -> Response:
        return _with_headers(FileResponse(app_dir / name, media_type=media_type))

    @app.get("/")
    def index() -> Response:
        return serve(APP_FILES["/"], "text/html; charset=utf-8")

    @app.get("/quant.js")
    def quant() -> Response:
        return serve(APP_FILES["/quant.js"], "text/javascript; charset=utf-8")

    @app.get("/examples/{name}")
    def example(name: str) -> Response:
        allowed = {
            p.name: p
            for p in sorted(examples.glob("*"))
            if p.is_file() and p.suffix in EXAMPLE_SUFFIXES
        }
        if name not in allowed:
            raise HTTPException(status_code=404, detail="exemplo inexistente")
        media = "application/json" if name.endswith(".json") else "text/csv; charset=utf-8"
        return _with_headers(FileResponse(allowed[name], media_type=media))

    return app


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m evquant.presentation_alerts.api --feed feed.json --db mesa.sqlite``"""
    import uvicorn

    from evquant.ingestion_cache.clock import SystemClock

    parser = argparse.ArgumentParser(
        description="Serve a Mesa de valor +EV e o mesa-feed (v1 ou v2)"
    )
    parser.add_argument("--feed", type=Path, required=True)
    parser.add_argument("--db", type=Path, required=True)
    parser.add_argument(
        "--status",
        type=Path,
        help="mesa-status.json do orquestrador (por omissão, ao lado do --feed)",
    )
    parser.add_argument("--app-dir", type=Path, default=Path(__file__).resolve().parents[3] / "app")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args(argv)
    log = ExecutionLog(args.db)
    try:
        app = create_app(
            feed_source=file_feed_source(args.feed),
            log=log,
            clock=SystemClock(),
            app_dir=args.app_dir,
            status_source=file_status_source(
                args.status or args.feed.with_name("mesa-status.json")
            ),
        )
        uvicorn.run(app, host=args.host, port=args.port)
    finally:
        log.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
