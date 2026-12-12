"""Orquestração de recolhas com transporte falso e relógio manual (sem rede)."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import timedelta

import pytest

from evquant.core_contracts.errors import ConfigurationError, SourceUnavailableError
from evquant.core_contracts.quality import QualityFlag
from evquant.ingestion_cache.breaker import SqliteCircuitBreaker
from evquant.ingestion_cache.breaker_policy import BreakerConfig, BreakerState
from evquant.ingestion_cache.clock import ManualClock
from evquant.ingestion_cache.fetcher import Fetcher, FetchStatus
from evquant.ingestion_cache.ports import (
    HttpRequest,
    HttpResponse,
    QuotaObservation,
    ResponseClass,
    ResponseKind,
)
from evquant.ingestion_cache.quota import QuotaConfig, QuotaPeriod, SqliteQuotaLedger
from evquant.ingestion_cache.rate_limiter import BucketConfig, SqliteRateLimiter
from evquant.ingestion_cache.sqlite_store import SqliteStore

SOURCE = "fake"
REQUEST = HttpRequest(
    url="https://api.example/v1/odds",
    params=(("league", "1"), ("key", "SECRET")),
    secret_params=frozenset({"key"}),
)
KEY = REQUEST.request_key()


@dataclass
class ScriptedTransport:
    """Devolve respostas por ordem; ``None`` simula falha de rede. Avança o relógio."""

    clock: ManualClock
    script: list[HttpResponse | None]
    latency: timedelta = timedelta(milliseconds=250)
    calls: list[HttpRequest] = field(default_factory=list)

    def send(self, request: HttpRequest, *, timeout_s: float) -> HttpResponse:
        self.calls.append(request)
        self.clock.advance(self.latency)
        response = self.script.pop(0)
        if response is None:
            raise SourceUnavailableError("ligação recusada")
        return response


class FakeClient:
    """Cliente mínimo: 200 ok, 429 rate limit, 402 quota, 5xx servidor, resto cliente."""

    def __init__(self, cost: int = 1) -> None:
        self._cost = cost

    @property
    def source_id(self) -> str:
        return SOURCE

    def request_cost(self, request: HttpRequest) -> int:
        return self._cost

    def classify(self, response: HttpResponse) -> ResponseClass:
        if response.status == 200:
            return ResponseClass(ResponseKind.OK)
        if response.status == 429:
            return ResponseClass(ResponseKind.RATE_LIMITED, retry_after_s=120.0)
        if response.status == 402:
            return ResponseClass(ResponseKind.QUOTA_EXHAUSTED)
        if response.status >= 500:
            return ResponseClass(ResponseKind.SERVER_ERROR)
        return ResponseClass(ResponseKind.CLIENT_ERROR)

    def quota_observation(self, response: HttpResponse) -> QuotaObservation | None:
        remaining = response.header("x-remaining")
        return None if remaining is None else QuotaObservation(remaining=int(remaining))


def ok(body: bytes = b"[]", **headers: str) -> HttpResponse:
    return HttpResponse(200, body, tuple(headers.items()))


Build = Callable[..., tuple[Fetcher, ScriptedTransport]]


@pytest.fixture
def build(store: SqliteStore, clock: ManualClock) -> Build:
    def make(
        script: list[HttpResponse | None],
        *,
        quota_limit: int = 100,
        bucket: BucketConfig | None = None,
    ) -> tuple[Fetcher, ScriptedTransport]:
        transport = ScriptedTransport(clock, list(script))
        fetcher = Fetcher(
            store=store,
            transport=transport,
            limiter=SqliteRateLimiter(
                store, {SOURCE: bucket or BucketConfig(capacity=100, refill_per_second=100.0)}
            ),
            quota=SqliteQuotaLedger(
                store, {SOURCE: QuotaConfig(limit=quota_limit, period=QuotaPeriod.MONTH)}
            ),
            breaker=SqliteCircuitBreaker(store, {SOURCE: BreakerConfig(failure_threshold=3)}),
            clock=clock,
        )
        return fetcher, transport

    return make


def test_success_then_duplicate(build: Build, store: SqliteStore, clock: ManualClock) -> None:
    start = clock.now_utc()
    fetcher, transport = build([ok(b"[1]"), ok(b"[1]")])
    first = fetcher.fetch(FakeClient(), REQUEST)
    second = fetcher.fetch(FakeClient(), REQUEST)
    assert first.status is FetchStatus.STORED
    assert first.ok
    assert second.status is FetchStatus.DUPLICATE
    assert first.snapshot is not None
    assert second.snapshot is not None
    assert first.snapshot.ingestion_seq_id == second.snapshot.ingestion_seq_id
    # fetched_at é lido depois da resposta: nunca antes de o dado existir.
    assert first.snapshot.effective_ts_utc == start + transport.latency
    assert first.request_key == KEY
    assert "SECRET" not in KEY
    assert store.fetch_log_outcomes(SOURCE, KEY) == ("stored", "duplicate")


def test_local_rate_limit_skips_without_calling(build: Build, store: SqliteStore) -> None:
    fetcher, transport = build([ok()], bucket=BucketConfig(capacity=1, refill_per_second=0.01))
    assert fetcher.fetch(FakeClient(), REQUEST).ok
    skipped = fetcher.fetch(FakeClient(), REQUEST)
    assert skipped.status is FetchStatus.SKIPPED_RATE_LIMIT
    assert skipped.retry_after_s is not None
    assert skipped.retry_after_s > 0
    assert QualityFlag.RATE_LIMITED in skipped.flags
    assert len(transport.calls) == 1
    assert store.fetch_log_outcomes(SOURCE, KEY) == ("stored", "skipped")


def test_local_quota_skips_without_calling(build: Build) -> None:
    fetcher, transport = build([ok()], quota_limit=2)
    skipped = fetcher.fetch(FakeClient(cost=3), REQUEST)
    assert skipped.status is FetchStatus.SKIPPED_QUOTA
    assert QualityFlag.QUOTA_EXHAUSTED in skipped.flags
    assert transport.calls == []


def test_server_errors_open_the_circuit(build: Build, store: SqliteStore) -> None:
    fetcher, transport = build([HttpResponse(503, b""), None, HttpResponse(500, b"")])
    statuses = [fetcher.fetch(FakeClient(), REQUEST).status for _ in range(4)]
    assert statuses == [
        FetchStatus.FAILED_HTTP,
        FetchStatus.FAILED_NETWORK,
        FetchStatus.FAILED_HTTP,
        FetchStatus.SKIPPED_CIRCUIT_OPEN,
    ]
    assert len(transport.calls) == 3
    snap = SqliteCircuitBreaker(store, {SOURCE: BreakerConfig()}).snapshot(SOURCE)
    assert snap.state is BreakerState.OPEN
    assert store.fetch_log_outcomes(SOURCE, KEY) == ("failed", "failed", "failed", "skipped")


def test_rate_limited_response_opens_with_retry_after(
    build: Build, store: SqliteStore, clock: ManualClock
) -> None:
    fetcher, transport = build([HttpResponse(429, b"slow down"), ok()])
    outcome = fetcher.fetch(FakeClient(), REQUEST)
    assert outcome.status is FetchStatus.FAILED_HTTP
    assert outcome.http_status == 429
    assert outcome.retry_after_s == 120.0
    assert QualityFlag.RATE_LIMITED in outcome.flags
    assert fetcher.fetch(FakeClient(), REQUEST).status is FetchStatus.SKIPPED_CIRCUIT_OPEN
    clock.advance(timedelta(seconds=121))
    assert fetcher.fetch(FakeClient(), REQUEST).ok  # sonda half-open com sucesso
    assert len(transport.calls) == 2


def test_quota_exhausted_response_blocks_period(build: Build) -> None:
    fetcher, transport = build([HttpResponse(402, b"")])
    outcome = fetcher.fetch(FakeClient(), REQUEST)
    assert outcome.status is FetchStatus.FAILED_HTTP
    assert QualityFlag.QUOTA_EXHAUSTED in outcome.flags
    assert fetcher.fetch(FakeClient(), REQUEST).status is FetchStatus.SKIPPED_QUOTA
    assert len(transport.calls) == 1


def test_client_errors_do_not_open_circuit(build: Build) -> None:
    fetcher, transport = build([HttpResponse(404, b"")] * 5)
    statuses = {fetcher.fetch(FakeClient(), REQUEST).status for _ in range(5)}
    assert statuses == {FetchStatus.FAILED_HTTP}
    assert len(transport.calls) == 5


def test_quota_observation_is_reconciled(
    build: Build, store: SqliteStore, clock: ManualClock
) -> None:
    fetcher, _ = build([ok(b"[]", **{"x-remaining": "0"})], quota_limit=100)
    assert fetcher.fetch(FakeClient(), REQUEST).ok
    ledger = SqliteQuotaLedger(store, {SOURCE: QuotaConfig(limit=100, period=QuotaPeriod.MONTH)})
    assert ledger.status(SOURCE, clock.now_utc()).remaining == 0
    assert fetcher.fetch(FakeClient(), REQUEST).status is FetchStatus.SKIPPED_QUOTA


def test_zero_cost_probe_rebases_usage_down(
    build: Build, store: SqliteStore, clock: ManualClock
) -> None:
    fetcher, _ = build([ok(b"[1]"), ok(b"[2]", **{"x-remaining": "99"})], quota_limit=100)
    assert fetcher.fetch(FakeClient(cost=5), REQUEST).ok
    ledger = SqliteQuotaLedger(store, {SOURCE: QuotaConfig(limit=100, period=QuotaPeriod.MONTH)})
    assert ledger.status(SOURCE, clock.now_utc()).used == 5
    probe = HttpRequest(url="https://api.example/v1/sports")
    assert fetcher.fetch(FakeClient(cost=0), probe).ok
    # a sonda grátis diz que a fonte só cobrou 1: o livro baixa (observe nunca o faria)
    assert ledger.status(SOURCE, clock.now_utc()).used == 1


def test_unconfigured_source_fails_closed(store: SqliteStore, clock: ManualClock) -> None:
    fetcher = Fetcher(
        store=store,
        transport=ScriptedTransport(clock, []),
        limiter=SqliteRateLimiter(store, {}),
        quota=SqliteQuotaLedger(store, {}),
        breaker=SqliteCircuitBreaker(store, {}),
        clock=clock,
    )
    with pytest.raises(ConfigurationError):
        fetcher.fetch(FakeClient(), REQUEST)


def test_timeout_must_be_positive(store: SqliteStore, clock: ManualClock) -> None:
    with pytest.raises(ValueError, match="timeout"):
        Fetcher(
            store=store,
            transport=ScriptedTransport(clock, []),
            limiter=SqliteRateLimiter(store, {}),
            quota=SqliteQuotaLedger(store, {}),
            breaker=SqliteCircuitBreaker(store, {}),
            clock=clock,
            timeout_s=0,
        )
