"""Livro de quotas por fonte e período (política pura + persistência SQLite).

O limite vem só de configuração e é *reconciliado* com o que a fonte reporta: o consumo usado
é sempre o máximo entre a contagem local e a da fonte (nunca diminui), e o limite efetivo é o
mínimo entre o configurado e o reportado. Errar para o lado conservador nunca gasta a mais.

Factos documentados à data (para escrever a configuração):

* The Odds API v4: cabeçalhos ``x-requests-remaining``, ``x-requests-used``,
  ``x-requests-last``; custo = mercados × regiões; ``OUT_OF_USAGE_CREDITS`` "for the month".
* OddsPapi v4: 1 pedido por chamada faturável; quota gratuita reposta às 00:00 UTC do dia 1
  de cada mês; ``GET /v4/account`` devolve ``request_limit`` e ``request_count`` sem gastar.

# TODO [VERIFY]: o instante de reposição da quota da The Odds API (dia do mês e fuso) não está
#   documentado nas páginas lidas; impacto: o livro pode bloquear até ao fim do mês UTC quando
#   a fonte já repôs. Fonte: painel de conta em the-odds-api.com e cabeçalhos x-requests-*.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum

from evquant.core_contracts.errors import ConfigurationError
from evquant.core_contracts.timeutils import ensure_utc, to_db_text
from evquant.ingestion_cache.ports import QuotaObservation
from evquant.ingestion_cache.sqlite_store import SqliteStore


class QuotaPeriod(StrEnum):
    DAY = "day"
    MONTH = "month"


@dataclass(frozen=True, slots=True)
class QuotaConfig:
    """``limit`` pedidos/créditos por ``period`` (UTC); ``reserve_high_priority`` fica guardado
    para pedidos de alta prioridade (janela de onzes e últimas 6 h)."""

    limit: int
    period: QuotaPeriod
    reserve_high_priority: int = 0

    def __post_init__(self) -> None:
        if isinstance(self.limit, bool) or not isinstance(self.limit, int) or self.limit <= 0:
            raise ConfigurationError(f"limit tem de ser inteiro > 0, recebido {self.limit!r}")
        if not isinstance(self.period, QuotaPeriod):
            raise ConfigurationError(f"period inválido: {self.period!r}")
        reserve = self.reserve_high_priority
        if (
            isinstance(reserve, bool)
            or not isinstance(reserve, int)
            or not 0 <= reserve < self.limit
        ):
            raise ConfigurationError(
                f"reserve_high_priority tem de estar em [0, limit): {reserve!r}"
            )


@dataclass(frozen=True, slots=True)
class QuotaDecision:
    allowed: bool
    used: int
    limit: int
    remaining: int
    reason: str = ""


def period_key(now_utc: datetime, period: QuotaPeriod) -> str:
    """Chave do período em UTC: ``YYYY-MM-DD`` (dia) ou ``YYYY-MM`` (mês)."""
    now = ensure_utc(now_utc, field="now_utc")
    return now.strftime("%Y-%m-%d") if period is QuotaPeriod.DAY else now.strftime("%Y-%m")


def effective_limit(config: QuotaConfig, observed_limit: int | None) -> int:
    return config.limit if observed_limit is None else min(config.limit, observed_limit)


def decide_spend(
    *,
    used: int,
    limit: int,
    cost: int,
    reserve_high_priority: int,
    high_priority: bool,
) -> QuotaDecision:
    """Decide se ``cost`` cabe no orçamento, respeitando a reserva de alta prioridade."""
    if isinstance(cost, bool) or not isinstance(cost, int) or cost < 0:
        raise ValueError(f"cost tem de ser inteiro >= 0, recebido {cost!r}")
    remaining = max(0, limit - used)
    usable = remaining if high_priority else max(0, remaining - reserve_high_priority)
    if cost <= usable:
        return QuotaDecision(allowed=True, used=used, limit=limit, remaining=remaining)
    reason = "quota esgotada" if remaining < cost else "reservado para alta prioridade"
    return QuotaDecision(allowed=False, used=used, limit=limit, remaining=remaining, reason=reason)


def reconcile_used(used_local: int, observation: QuotaObservation, limit: int) -> int:
    """Consumo conservador: o máximo entre o local e o que a fonte reporta (nunca diminui)."""
    candidates = [used_local]
    if observation.used is not None:
        candidates.append(observation.used)
    if observation.remaining is not None:
        candidates.append(limit - observation.remaining)
    return max(0, *candidates)


def rebased_used(used_local: int, observation: QuotaObservation, limit: int) -> int:
    """Consumo depois de uma sonda de custo 0 (pedido que a fonte não cobra).

    A sonda não acrescenta consumo, por isso o contador da fonte é a verdade: a contagem local só
    existe para ser conservadora entre observações (pedidos falhados, respostas vazias que a fonte
    não cobra) e para períodos que não coincidem com o da fonte (reposição a meio do mês). Entre
    os dois números da fonte fica o maior. Sem números, mantém-se o local."""
    reported: list[int] = []
    if observation.used is not None:
        reported.append(observation.used)
    if observation.remaining is not None:
        reported.append(limit - observation.remaining)
    if not reported:
        return used_local
    return max(0, *reported)


def _read(conn: sqlite3.Connection, source: str, key: str) -> tuple[int, int | None]:
    row = conn.execute(
        "SELECT used, observed_limit FROM quota_ledger WHERE source = ? AND period_key = ?",
        (source, key),
    ).fetchone()
    if row is None:
        return 0, None
    return int(row[0]), None if row[1] is None else int(row[1])


def _write(
    conn: sqlite3.Connection,
    *,
    source: str,
    key: str,
    used: int,
    observed: int | None,
    now_utc: datetime,
) -> None:
    conn.execute(
        "INSERT INTO quota_ledger (source, period_key, used, observed_limit, updated_at_utc) "
        "VALUES (?, ?, ?, ?, ?) ON CONFLICT (source, period_key) DO UPDATE SET "
        "used = excluded.used, observed_limit = excluded.observed_limit, "
        "updated_at_utc = excluded.updated_at_utc",
        (source, key, used, observed, to_db_text(now_utc)),
    )


class SqliteQuotaLedger:
    """Livro de quotas persistido; fonte sem configuração é recusada (fail-closed)."""

    def __init__(self, store: SqliteStore, configs: Mapping[str, QuotaConfig]) -> None:
        self._store = store
        self._configs = dict(configs)

    def config(self, source: str) -> QuotaConfig:
        try:
            return self._configs[source]
        except KeyError:
            raise ConfigurationError(f"fonte sem quota configurada: {source!r}") from None

    def status(self, source: str, now_utc: datetime) -> QuotaDecision:
        """Estado atual (sem gastar)."""
        config = self.config(source)
        with self._store.transaction() as conn:
            used, observed = _read(conn, source, period_key(now_utc, config.period))
        return decide_spend(
            used=used,
            limit=effective_limit(config, observed),
            cost=0,
            reserve_high_priority=config.reserve_high_priority,
            high_priority=True,
        )

    def try_spend(
        self, source: str, now_utc: datetime, cost: int, *, high_priority: bool = False
    ) -> QuotaDecision:
        """Reserva ``cost`` antes do pedido (conservador: falhas de rede também contam)."""
        config = self.config(source)
        key = period_key(now_utc, config.period)
        with self._store.transaction() as conn:
            used, observed = _read(conn, source, key)
            decision = decide_spend(
                used=used,
                limit=effective_limit(config, observed),
                cost=cost,
                reserve_high_priority=config.reserve_high_priority,
                high_priority=high_priority,
            )
            if not decision.allowed:
                return decision
            _write(
                conn, source=source, key=key, used=used + cost, observed=observed, now_utc=now_utc
            )
        return QuotaDecision(
            allowed=True,
            used=used + cost,
            limit=decision.limit,
            remaining=max(0, decision.limit - used - cost),
        )

    def observe(self, source: str, now_utc: datetime, observation: QuotaObservation) -> int:
        """Reconcilia com o estado reportado pela fonte; devolve o consumo resultante."""
        config = self.config(source)
        key = period_key(now_utc, config.period)
        reported_limit = observation.limit
        if (
            reported_limit is None
            and observation.used is not None
            and observation.remaining is not None
        ):
            reported_limit = observation.used + observation.remaining
        with self._store.transaction() as conn:
            used, observed = _read(conn, source, key)
            if reported_limit is not None:
                observed = reported_limit if observed is None else min(observed, reported_limit)
            new_used = reconcile_used(used, observation, effective_limit(config, observed))
            _write(conn, source=source, key=key, used=new_used, observed=observed, now_utc=now_utc)
        return new_used

    def rebase_from_probe(
        self, source: str, now_utc: datetime, observation: QuotaObservation
    ) -> int:
        """Alinha o consumo com o contador da fonte a partir de uma sonda de custo 0.

        Ao contrário de :meth:`observe`, pode baixar o consumo: só é chamado com a resposta de um
        pedido que a fonte não cobra (``/v4/sports`` da The Odds API, ``/status`` da API-Football),
        lida depois de todos os pedidos anteriores (um só processo, garantido pelo trinco do
        orquestrador). Corrige períodos desalinhados e créditos não cobrados pela fonte."""
        config = self.config(source)
        key = period_key(now_utc, config.period)
        reported_limit = observation.limit
        if (
            reported_limit is None
            and observation.used is not None
            and observation.remaining is not None
        ):
            reported_limit = observation.used + observation.remaining
        with self._store.transaction() as conn:
            used, observed = _read(conn, source, key)
            if reported_limit is not None:
                observed = reported_limit if observed is None else min(observed, reported_limit)
            new_used = rebased_used(used, observation, effective_limit(config, observed))
            _write(conn, source=source, key=key, used=new_used, observed=observed, now_utc=now_utc)
        return new_used

    def mark_exhausted(self, source: str, now_utc: datetime) -> None:
        """A fonte respondeu "quota esgotada": bloqueia o resto do período."""
        config = self.config(source)
        key = period_key(now_utc, config.period)
        with self._store.transaction() as conn:
            used, observed = _read(conn, source, key)
            limit = effective_limit(config, observed)
            _write(
                conn,
                source=source,
                key=key,
                used=max(used, limit),
                observed=observed,
                now_utc=now_utc,
            )
