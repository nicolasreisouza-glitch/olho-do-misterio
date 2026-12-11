"""Máquina de estados pura do circuit breaker (CLOSED → OPEN → HALF_OPEN → CLOSED).

* CLOSED: pedidos passam; ``failure_threshold`` falhas seguidas (ou um 429) abrem o circuito.
* OPEN: pedidos recusados até ``open_until_utc``. O k-ésimo período aberto consecutivo dura
  ``min(max_backoff_s, base_backoff_s · 2**k) · (1 + j)`` segundos, com ``j`` em
  ``[0, jitter_max_frac)`` derivado de ``sha256(source_id|k)``: jitter determinístico, logo
  reproduzível em replay e diferente entre fontes (evita reaberturas sincronizadas).
* HALF_OPEN: depois do período aberto, passam no máximo ``half_open_max_probes`` pedidos de
  teste. Sucesso fecha e reinicia o backoff; falha reabre com ``k + 1``.

Respostas tardias (SUCCESS/FAILURE recebidas com o circuito OPEN) não mudam o estado.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from datetime import datetime, timedelta
from enum import StrEnum

from evquant.core_contracts.errors import CircuitOpenError, ConfigurationError
from evquant.core_contracts.timeutils import ensure_utc


class BreakerState(StrEnum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"


class BreakerEvent(StrEnum):
    REQUEST = "request"
    SUCCESS = "success"
    FAILURE = "failure"
    RATE_LIMITED = "rate_limited"


@dataclass(frozen=True, slots=True)
class BreakerConfig:
    failure_threshold: int = 3
    base_backoff_s: float = 30.0
    max_backoff_s: float = 1800.0
    jitter_max_frac: float = 0.2
    half_open_max_probes: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.failure_threshold, bool) or self.failure_threshold < 1:
            raise ConfigurationError("failure_threshold tem de ser >= 1")
        if not (math.isfinite(self.base_backoff_s) and self.base_backoff_s > 0):
            raise ConfigurationError("base_backoff_s tem de ser finito e > 0")
        if not (math.isfinite(self.max_backoff_s) and self.max_backoff_s >= self.base_backoff_s):
            raise ConfigurationError("max_backoff_s tem de ser finito e >= base_backoff_s")
        if not (math.isfinite(self.jitter_max_frac) and 0.0 <= self.jitter_max_frac < 1.0):
            raise ConfigurationError("jitter_max_frac tem de estar em [0, 1)")
        if isinstance(self.half_open_max_probes, bool) or self.half_open_max_probes < 1:
            raise ConfigurationError("half_open_max_probes tem de ser >= 1")


@dataclass(frozen=True, slots=True)
class BreakerSnapshot:
    state: BreakerState = BreakerState.CLOSED
    consecutive_failures: int = 0
    open_count: int = 0
    open_until_utc: datetime | None = None
    probes_in_flight: int = 0


def deterministic_jitter(source_id: str, k: int, max_frac: float) -> float:
    """Fração em ``[0, max_frac)`` derivada de ``sha256(f"{source_id}|{k}")``."""
    digest = hashlib.sha256(f"{source_id}|{k}".encode()).digest()
    unit = int.from_bytes(digest[:8], "big") / float(2**64)
    return unit * max_frac


def backoff_seconds(source_id: str, k: int, config: BreakerConfig) -> float:
    """Duração do k-ésimo período aberto consecutivo (k >= 0)."""
    if k < 0:
        raise ValueError(f"k tem de ser >= 0, recebido {k}")
    base = min(config.max_backoff_s, config.base_backoff_s * 2.0 ** min(k, 64))
    return base * (1.0 + deterministic_jitter(source_id, k, config.jitter_max_frac))


def can_request(snapshot: BreakerSnapshot, now_utc: datetime, config: BreakerConfig) -> bool:
    """O breaker deixa passar um pedido agora?"""
    now = ensure_utc(now_utc, field="now_utc")
    if snapshot.state is BreakerState.CLOSED:
        return True
    if snapshot.state is BreakerState.OPEN:
        return snapshot.open_until_utc is not None and now >= snapshot.open_until_utc
    return snapshot.probes_in_flight < config.half_open_max_probes


def _open(
    snapshot: BreakerSnapshot,
    now: datetime,
    *,
    source_id: str,
    config: BreakerConfig,
    failures: int,
    retry_after_s: float | None,
) -> BreakerSnapshot:
    wait = backoff_seconds(source_id, snapshot.open_count, config)
    if retry_after_s is not None and math.isfinite(retry_after_s) and retry_after_s > wait:
        wait = retry_after_s
    return BreakerSnapshot(
        state=BreakerState.OPEN,
        consecutive_failures=failures,
        open_count=snapshot.open_count + 1,
        open_until_utc=now + timedelta(seconds=wait),
        probes_in_flight=0,
    )


def next_state(
    snapshot: BreakerSnapshot,
    event: BreakerEvent,
    now_utc: datetime,
    *,
    source_id: str,
    config: BreakerConfig,
    retry_after_s: float | None = None,
) -> BreakerSnapshot:
    """Transição pura. ``REQUEST`` recusado levanta :class:`CircuitOpenError`."""
    now = ensure_utc(now_utc, field="now_utc")
    state = snapshot.state
    if event is BreakerEvent.REQUEST:
        if not can_request(snapshot, now, config):
            raise CircuitOpenError(f"{source_id}: circuito {state.value} recusa pedidos agora")
        if state is BreakerState.CLOSED:
            return snapshot
        if state is BreakerState.OPEN:
            return replace(snapshot, state=BreakerState.HALF_OPEN, probes_in_flight=1)
        return replace(snapshot, probes_in_flight=snapshot.probes_in_flight + 1)

    if state is BreakerState.OPEN:
        if event is BreakerEvent.RATE_LIMITED and retry_after_s is not None:
            until = now + timedelta(seconds=max(0.0, retry_after_s))
            if snapshot.open_until_utc is None or until > snapshot.open_until_utc:
                return replace(snapshot, open_until_utc=until)
        return snapshot

    if event is BreakerEvent.SUCCESS:
        if state is BreakerState.HALF_OPEN:
            return BreakerSnapshot()
        return replace(snapshot, consecutive_failures=0)

    failures = snapshot.consecutive_failures + 1
    if event is BreakerEvent.RATE_LIMITED or state is BreakerState.HALF_OPEN:
        return _open(
            snapshot,
            now,
            source_id=source_id,
            config=config,
            failures=failures,
            retry_after_s=retry_after_s,
        )
    if failures >= config.failure_threshold:
        return _open(
            snapshot, now, source_id=source_id, config=config, failures=failures, retry_after_s=None
        )
    return replace(snapshot, consecutive_failures=failures)
