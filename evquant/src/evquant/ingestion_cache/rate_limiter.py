"""Token bucket por fonte: política pura + persistência SQLite.

Os parâmetros vêm só de configuração. Valores documentados à data (para escrever a
configuração, não usados como default):

* OddsPapi v4: ``/v4/odds-by-tournaments`` exige >= 1 s entre chamadas por chave
  (capacity=1, refill_per_second=1); ``/v4/odds`` >= 0,5 s.
* The Odds API v4: "currently 30 API calls per second" (página de códigos de erro).

# TODO [VERIFY]: rever estes valores nas páginas oficiais antes de cada época; impacto: 429
#   (OddsPapi cobra a chamada recusada com RATE_LIMITED). Fontes: oddspapi.io/docs/errors,
#   the-odds-api.com/liveapi/guides/v4/api-error-codes.html.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime

from evquant.core_contracts.errors import ConfigurationError
from evquant.core_contracts.timeutils import ensure_utc, from_db_text, to_db_text
from evquant.ingestion_cache.sqlite_store import SqliteStore


@dataclass(frozen=True, slots=True)
class BucketConfig:
    capacity: float
    refill_per_second: float

    def __post_init__(self) -> None:
        for name in ("capacity", "refill_per_second"):
            value = getattr(self, name)
            if not (isinstance(value, int | float) and math.isfinite(value) and value > 0):
                raise ConfigurationError(f"{name} tem de ser finito e > 0, recebido {value!r}")


@dataclass(frozen=True, slots=True)
class BucketState:
    tokens: float
    updated_at_utc: datetime


@dataclass(frozen=True, slots=True)
class RateDecision:
    allowed: bool
    retry_after_s: float
    state: BucketState


def refill(state: BucketState, now_utc: datetime, config: BucketConfig) -> BucketState:
    """Repõe fichas pelo tempo decorrido. Tempo para trás não repõe nem recua o estado."""
    now = ensure_utc(now_utc, field="now_utc")
    if now <= state.updated_at_utc:
        return state
    elapsed = (now - state.updated_at_utc).total_seconds()
    tokens = min(config.capacity, state.tokens + elapsed * config.refill_per_second)
    return BucketState(tokens=tokens, updated_at_utc=now)


def acquire(
    state: BucketState | None, now_utc: datetime, cost: float, config: BucketConfig
) -> RateDecision:
    """Tenta gastar ``cost`` fichas; balde novo começa cheio."""
    if not (math.isfinite(cost) and cost > 0):
        raise ValueError(f"cost tem de ser finito e > 0, recebido {cost}")
    if cost > config.capacity:
        raise ConfigurationError(f"cost {cost} excede a capacidade {config.capacity}: nunca passa")
    now = ensure_utc(now_utc, field="now_utc")
    current = (
        BucketState(tokens=config.capacity, updated_at_utc=now)
        if state is None
        else refill(state, now, config)
    )
    if current.tokens >= cost:
        after = BucketState(tokens=current.tokens - cost, updated_at_utc=current.updated_at_utc)
        return RateDecision(allowed=True, retry_after_s=0.0, state=after)
    wait = (cost - current.tokens) / config.refill_per_second
    return RateDecision(allowed=False, retry_after_s=wait, state=current)


class SqliteRateLimiter:
    """Token buckets persistidos; uma fonte sem configuração é recusada (fail-closed)."""

    def __init__(self, store: SqliteStore, configs: Mapping[str, BucketConfig]) -> None:
        self._store = store
        self._configs = dict(configs)

    def _config(self, source: str) -> BucketConfig:
        try:
            return self._configs[source]
        except KeyError:
            raise ConfigurationError(f"fonte sem rate limit configurado: {source!r}") from None

    def try_acquire(self, source: str, now_utc: datetime, cost: float = 1.0) -> RateDecision:
        config = self._config(source)
        with self._store.transaction() as conn:
            row = conn.execute(
                "SELECT tokens, updated_at_utc FROM rate_buckets WHERE source = ?", (source,)
            ).fetchone()
            state = (
                None
                if row is None
                else BucketState(tokens=float(row[0]), updated_at_utc=from_db_text(row[1]))
            )
            decision = acquire(state, now_utc, cost, config)
            conn.execute(
                "INSERT INTO rate_buckets (source, tokens, updated_at_utc) VALUES (?, ?, ?) "
                "ON CONFLICT (source) DO UPDATE SET tokens = excluded.tokens, "
                "updated_at_utc = excluded.updated_at_utc",
                (source, decision.state.tokens, to_db_text(decision.state.updated_at_utc)),
            )
        return decision
