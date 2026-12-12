"""Orquestração de uma recolha (casca imperativa): breaker → rate limit → quota → envio → snapshot.

Política de falha (fail-open controlado): problemas de acesso a uma fonte nunca levantam
exceção para o chamador; devolvem um :class:`FetchOutcome` com flags (``CIRCUIT_OPEN``,
``RATE_LIMITED``, ``QUOTA_EXHAUSTED``, ``SOURCE_UNAVAILABLE``) e ficam no ``fetch_log``.
Erros de configuração (fonte sem rate limit/quota/breaker) levantam (fail-closed).

``fetched_at_utc`` é lido *depois* de a resposta chegar: o dado não existia no sistema antes.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from evquant.core_contracts.errors import SourceUnavailableError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.timeutils import Clock
from evquant.ingestion_cache.breaker import SqliteCircuitBreaker
from evquant.ingestion_cache.breaker_policy import BreakerEvent
from evquant.ingestion_cache.ports import (
    HttpRequest,
    HttpTransport,
    ResponseKind,
    SourceClient,
)
from evquant.ingestion_cache.quota import SqliteQuotaLedger
from evquant.ingestion_cache.rate_limiter import SqliteRateLimiter
from evquant.ingestion_cache.sqlite_store import SnapshotWrite, SqliteStore


class FetchStatus(StrEnum):
    STORED = "stored"
    DUPLICATE = "duplicate"
    SKIPPED_CIRCUIT_OPEN = "skipped_circuit_open"
    SKIPPED_RATE_LIMIT = "skipped_rate_limit"
    SKIPPED_QUOTA = "skipped_quota"
    FAILED_NETWORK = "failed_network"
    FAILED_HTTP = "failed_http"


@dataclass(frozen=True, slots=True)
class FetchOutcome:
    status: FetchStatus
    request_key: str
    snapshot: SnapshotWrite | None = None
    http_status: int | None = None
    retry_after_s: float | None = None
    flags: frozenset[QualityFlag] = frozenset()

    @property
    def ok(self) -> bool:
        return self.status in (FetchStatus.STORED, FetchStatus.DUPLICATE)


class Fetcher:
    def __init__(
        self,
        *,
        store: SqliteStore,
        transport: HttpTransport,
        limiter: SqliteRateLimiter,
        quota: SqliteQuotaLedger,
        breaker: SqliteCircuitBreaker,
        clock: Clock,
        timeout_s: float = 20.0,
    ) -> None:
        if timeout_s <= 0:
            raise ValueError("timeout_s tem de ser > 0")
        self._store = store
        self._transport = transport
        self._limiter = limiter
        self._quota = quota
        self._breaker = breaker
        self._clock = clock
        self._timeout_s = timeout_s

    def _skip(
        self,
        client: SourceClient,
        key: str,
        status: FetchStatus,
        flags: frozenset[QualityFlag],
        detail: str,
        retry_after_s: float | None = None,
    ) -> FetchOutcome:
        self._store.record_attempt(
            source=client.source_id,
            request_key=key,
            fetched_at_utc=self._clock.now_utc(),
            outcome="skipped",
            flags=flags,
            detail=detail,
        )
        return FetchOutcome(status, key, retry_after_s=retry_after_s, flags=flags)

    def fetch(
        self, client: SourceClient, request: HttpRequest, *, high_priority: bool = False
    ) -> FetchOutcome:
        source = client.source_id
        key = request.request_key()
        now = self._clock.now_utc()

        if not self._breaker.would_allow(source, now):
            flags = frozenset({QualityFlag.CIRCUIT_OPEN, QualityFlag.SOURCE_UNAVAILABLE})
            return self._skip(client, key, FetchStatus.SKIPPED_CIRCUIT_OPEN, flags, "circuit_open")

        rate = self._limiter.try_acquire(source, now)
        if not rate.allowed:
            flags = frozenset({QualityFlag.RATE_LIMITED})
            return self._skip(
                client, key, FetchStatus.SKIPPED_RATE_LIMIT, flags, "rate_limit", rate.retry_after_s
            )

        spend = self._quota.try_spend(
            source, now, client.request_cost(request), high_priority=high_priority
        )
        if not spend.allowed:
            flags = frozenset({QualityFlag.QUOTA_EXHAUSTED})
            return self._skip(client, key, FetchStatus.SKIPPED_QUOTA, flags, spend.reason)

        if not self._breaker.acquire(source, now):
            flags = frozenset({QualityFlag.CIRCUIT_OPEN, QualityFlag.SOURCE_UNAVAILABLE})
            return self._skip(client, key, FetchStatus.SKIPPED_CIRCUIT_OPEN, flags, "circuit_open")

        try:
            response = self._transport.send(request, timeout_s=self._timeout_s)
        except SourceUnavailableError as exc:
            failed_at = self._clock.now_utc()
            self._breaker.record(source, BreakerEvent.FAILURE, failed_at)
            flags = frozenset({QualityFlag.SOURCE_UNAVAILABLE})
            self._store.record_attempt(
                source=source,
                request_key=key,
                fetched_at_utc=failed_at,
                outcome="failed",
                flags=flags,
                detail=str(exc),
            )
            return FetchOutcome(FetchStatus.FAILED_NETWORK, key, flags=flags)

        fetched_at = self._clock.now_utc()
        observation = client.quota_observation(response)
        if observation is not None:
            if client.request_cost(request) == 0:
                # Sonda que a fonte não cobra: o contador dela passa a mandar (ver quota.py).
                self._quota.rebase_from_probe(source, fetched_at, observation)
            else:
                self._quota.observe(source, fetched_at, observation)
        verdict = client.classify(response)

        if verdict.kind is ResponseKind.OK:
            self._breaker.record(source, BreakerEvent.SUCCESS, fetched_at)
            write = self._store.record_fetch(
                source=source,
                request_key=key,
                body=response.body,
                http_status=response.status,
                fetched_at_utc=fetched_at,
            )
            status = FetchStatus.STORED if write.inserted else FetchStatus.DUPLICATE
            return FetchOutcome(status, key, snapshot=write, http_status=response.status)

        error_flags: frozenset[QualityFlag]
        if verdict.kind is ResponseKind.RATE_LIMITED:
            self._breaker.record(
                source, BreakerEvent.RATE_LIMITED, fetched_at, retry_after_s=verdict.retry_after_s
            )
            error_flags = frozenset({QualityFlag.RATE_LIMITED, QualityFlag.SOURCE_UNAVAILABLE})
        elif verdict.kind is ResponseKind.QUOTA_EXHAUSTED:
            self._quota.mark_exhausted(source, fetched_at)
            self._breaker.record(source, BreakerEvent.SUCCESS, fetched_at)
            error_flags = frozenset({QualityFlag.QUOTA_EXHAUSTED})
        elif verdict.kind is ResponseKind.SERVER_ERROR:
            self._breaker.record(source, BreakerEvent.FAILURE, fetched_at)
            error_flags = frozenset({QualityFlag.SOURCE_UNAVAILABLE})
        else:
            # 4xx: o pedido está errado, a fonte está saudável — não abre o circuito.
            self._breaker.record(source, BreakerEvent.SUCCESS, fetched_at)
            error_flags = frozenset()
        self._store.record_attempt(
            source=source,
            request_key=key,
            fetched_at_utc=fetched_at,
            outcome="failed",
            flags=error_flags,
            http_status=response.status,
            detail=f"{verdict.kind.value}: {verdict.detail}",
        )
        return FetchOutcome(
            FetchStatus.FAILED_HTTP,
            key,
            http_status=response.status,
            retry_after_s=verdict.retry_after_s,
            flags=error_flags,
        )
