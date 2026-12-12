"""Relógios concretos. Único módulo autorizado a ler o relógio do sistema."""

from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta

from evquant.core_contracts.timeutils import ensure_utc


class SystemClock:
    """Relógio real (UTC)."""

    def now_utc(self) -> datetime:
        return datetime.now(UTC)


class ManualClock:
    """Relógio controlado (replay e testes): só avança quando lhe mandam."""

    def __init__(self, start_utc: datetime) -> None:
        self._now = ensure_utc(start_utc, field="start_utc")

    def now_utc(self) -> datetime:
        return self._now

    def advance(self, delta: timedelta) -> datetime:
        if delta < timedelta(0):
            raise ValueError("ManualClock não anda para trás")
        self._now = self._now + delta
        return self._now

    def set(self, value: datetime) -> None:
        self._now = ensure_utc(value, field="value")


def sleep_seconds(seconds: float) -> None:
    """Espera real (casca do orquestrador). Vive aqui: é o único módulo que toca no relógio."""
    if not seconds >= 0:
        raise ValueError(f"seconds tem de ser >= 0, recebido {seconds!r}")
    time.sleep(seconds)
