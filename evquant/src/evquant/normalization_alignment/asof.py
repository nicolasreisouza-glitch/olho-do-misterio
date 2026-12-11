"""Join as-of causal: para cada chave ``(jogo, mercado, casa)``, a última cotação conhecida em
``t_decision_utc``.

Regras (vetorizadas com numpy sobre microssegundos UTC exatos):

1. Elegível ⇔ ``effective_ts_utc <= t_decision_utc`` e não é odd de fecho (as de fecho só
   servem para CLV, ver :func:`select_closing`). Registos do futuro são contados em
   ``future_excluded`` e assinalados com ``FUTURE_EXCLUDED``; nunca influenciam a escolha.
2. Ordem total ``(effective_ts_utc ASC, source_priority ASC, ingestion_seq_id ASC)``; escolhe-se
   o último. Logo, no mesmo instante, vence a prioridade numericamente maior e, depois, a
   ingestão mais recente. Empate exato nos três com odds diferentes levanta
   :class:`AlignmentAmbiguityError` (fail-closed).
3. ``t_decision_utc >= kickoff_utc`` → ``AFTER_KICKOFF`` (sem cotação). Sem elegíveis →
   ``MISSING``. Idade ``> max_staleness`` → ``STALE`` (a cotação é devolvida só para auditoria).
4. Cada seleção é reverificada com ``require_decision_window`` (defesa em profundidade).

:func:`filter_asof` aplica a mesma regra de elegibilidade a entradas de modelos (resultados,
métricas xG): só ``effective_ts_utc <= t_decision_utc``, e só para decidir antes do kickoff.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from enum import StrEnum
from typing import Generic, TypeVar

import numpy as np
import numpy.typing as npt

from evquant.core_contracts.errors import AlignmentAmbiguityError, CausalityViolationError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import ClosingRecord, MarketKey, OddsQuote
from evquant.core_contracts.timeutils import (
    ensure_utc,
    epoch_microseconds,
    require_decision_window,
)

_MICROS_PER_SECOND = 1_000_000
T = TypeVar("T")


@dataclass(frozen=True, slots=True, order=True)
class AsOfKey:
    """Chave do join. Ordenável (match, tipo, linha, casa) para saídas determinísticas."""

    match_id: str
    market_kind: str
    line: float
    has_line: bool
    book_id: str

    @classmethod
    def of(cls, match_id: str, market: MarketKey, book_id: str) -> AsOfKey:
        return cls(
            match_id=match_id,
            market_kind=market.kind.value,
            line=0.0 if market.line is None else market.line,
            has_line=market.line is not None,
            book_id=book_id,
        )

    @classmethod
    def of_quote(cls, quote: OddsQuote) -> AsOfKey:
        return cls.of(quote.match_id, quote.market, quote.book_id)


class AsOfStatus(StrEnum):
    SELECTED = "selected"
    MISSING = "missing"
    STALE = "stale"
    AFTER_KICKOFF = "after_kickoff"


@dataclass(frozen=True, slots=True)
class AsOfResult:
    key: AsOfKey
    status: AsOfStatus
    quote: OddsQuote | None
    age_seconds: float | None
    future_excluded: int
    flags: tuple[QualityFlag, ...]

    @property
    def usable(self) -> bool:
        """Só ``SELECTED`` pode alimentar uma decisão."""
        return self.status is AsOfStatus.SELECTED


def _flags(*groups: Iterable[QualityFlag]) -> tuple[QualityFlag, ...]:
    return tuple(sorted({f for group in groups for f in group}, key=lambda f: f.value))


def _int_array(values: Sequence[int]) -> npt.NDArray[np.int64]:
    return np.asarray(values, dtype=np.int64)


def asof_select(
    quotes: Sequence[OddsQuote],
    *,
    t_decision_utc: datetime,
    max_staleness: timedelta,
    expected: Iterable[AsOfKey] = (),
) -> tuple[AsOfResult, ...]:
    """Seleção as-of de todas as chaves presentes em ``quotes`` e em ``expected``.

    Levanta ``ValueError`` se ``max_staleness <= 0`` ou se uma chave tiver kickoffs diferentes.
    """
    t_dec = ensure_utc(t_decision_utc, field="t_decision_utc")
    if max_staleness <= timedelta(0):
        raise ValueError(f"max_staleness tem de ser > 0, recebido {max_staleness}")
    t_us = epoch_microseconds(t_dec)
    max_age_us = max_staleness // timedelta(microseconds=1)

    keys = sorted({AsOfKey.of_quote(q) for q in quotes} | set(expected))
    group_of = {key: index for index, key in enumerate(keys)}
    kickoff: dict[int, datetime] = {}
    for quote in quotes:
        slot = group_of[AsOfKey.of_quote(quote)]
        seen = kickoff.setdefault(slot, quote.kickoff_utc)
        if seen != quote.kickoff_utc:
            raise ValueError(f"kickoffs diferentes na mesma chave: {keys[slot]}")

    n_groups = len(keys)
    group = _int_array([group_of[AsOfKey.of_quote(q)] for q in quotes])
    effective = _int_array([epoch_microseconds(q.effective_ts_utc) for q in quotes])
    priority = _int_array([q.source_priority for q in quotes])
    seq = _int_array([q.ingestion_seq_id for q in quotes])
    closing = np.asarray([q.is_closing for q in quotes], dtype=np.bool_)

    future = (effective > t_us) & ~closing
    eligible = (effective <= t_us) & ~closing
    future_count = np.bincount(group[future], minlength=n_groups)

    idx = np.flatnonzero(eligible)
    order = idx[np.lexsort((seq[idx], priority[idx], effective[idx], group[idx]))]
    ordered_groups = group[order]
    is_last = np.ones(order.size, dtype=np.bool_)
    if order.size > 1:
        is_last[:-1] = ordered_groups[:-1] != ordered_groups[1:]
    winner = np.full(n_groups, -1, dtype=np.int64)
    winner[ordered_groups[is_last]] = order[is_last]

    # Empate exato no último lugar: mesma chave e mesmos (effective, priority, seq).
    if order.size > 1:
        tied = (
            (ordered_groups[:-1] == ordered_groups[1:])
            & (effective[order[:-1]] == effective[order[1:]])
            & (priority[order[:-1]] == priority[order[1:]])
            & (seq[order[:-1]] == seq[order[1:]])
            & is_last[1:]
        )
        for tie in np.flatnonzero(tied).tolist():
            first, second = quotes[int(order[tie])], quotes[int(order[tie + 1])]
            if first.odds != second.odds:
                raise AlignmentAmbiguityError(
                    f"{keys[int(ordered_groups[tie])]}: duas cotações empatadas em "
                    f"(effective_ts, prioridade, seq) com odds {first.odds} vs {second.odds}"
                )

    results: list[AsOfResult] = []
    for index, key in enumerate(keys):
        excluded = int(future_count[index])
        future_flag = (QualityFlag.FUTURE_EXCLUDED,) if excluded else ()
        kick = kickoff.get(index)
        if kick is not None and t_dec >= kick:
            results.append(
                AsOfResult(
                    key,
                    AsOfStatus.AFTER_KICKOFF,
                    None,
                    None,
                    excluded,
                    _flags((QualityFlag.AFTER_KICKOFF,), future_flag),
                )
            )
            continue
        position = int(winner[index])
        if position < 0:
            results.append(
                AsOfResult(
                    key,
                    AsOfStatus.MISSING,
                    None,
                    None,
                    excluded,
                    _flags((QualityFlag.MISSING,), future_flag),
                )
            )
            continue
        quote = quotes[position]
        require_decision_window(
            effective_ts_utc=quote.effective_ts_utc,
            t_decision_utc=t_dec,
            kickoff_utc=quote.kickoff_utc,
        )
        age_us = t_us - int(effective[position])
        stale = age_us > max_age_us
        results.append(
            AsOfResult(
                key=key,
                status=AsOfStatus.STALE if stale else AsOfStatus.SELECTED,
                quote=quote,
                age_seconds=age_us / _MICROS_PER_SECOND,
                future_excluded=excluded,
                flags=_flags(quote.flags, future_flag, (QualityFlag.STALE,) if stale else ()),
            )
        )
    return tuple(results)


def max_input_effective_ts(results: Iterable[AsOfResult]) -> datetime:
    """Maior ``effective_ts_utc`` entre as seleções utilizáveis (para ``DecisionRecord``)."""
    stamps = [r.quote.effective_ts_utc for r in results if r.usable and r.quote is not None]
    if not stamps:
        raise ValueError("nenhuma seleção utilizável")
    return max(stamps)


def select_closing(quotes: Sequence[OddsQuote], key: AsOfKey) -> ClosingRecord | None:
    """Última odd de fecho (``is_closing``) da chave, como :class:`ClosingRecord`.

    Mesma ordem total do as-of. Uma odd de fecho posterior ao kickoff levanta
    :class:`CausalityViolationError` (nunca é usada para CLV).
    """
    candidates = [q for q in quotes if q.is_closing and AsOfKey.of_quote(q) == key]
    for quote in candidates:
        if quote.effective_ts_utc > quote.kickoff_utc:
            raise CausalityViolationError(f"{key}: odd de fecho posterior ao kickoff")
    if not candidates:
        return None
    ordered = sorted(
        candidates, key=lambda q: (q.effective_ts_utc, q.source_priority, q.ingestion_seq_id)
    )
    last = ordered[-1]
    if len(ordered) > 1:
        previous = ordered[-2]
        same_rank = (previous.effective_ts_utc, previous.source_priority, previous.ingestion_seq_id)
        if same_rank == (last.effective_ts_utc, last.source_priority, last.ingestion_seq_id) and (
            previous.odds != last.odds
        ):
            raise AlignmentAmbiguityError(f"{key}: odds de fecho empatadas e diferentes")
    return ClosingRecord(
        match_id=last.match_id,
        market=last.market,
        book_id=last.book_id,
        closing_odds=last.odds,
        closing_ts_utc=last.effective_ts_utc,
        kickoff_utc=last.kickoff_utc,
        source=last.source,
        flags=last.flags,
    )


@dataclass(frozen=True, slots=True)
class AsOfFilter(Generic[T]):
    """Entradas elegíveis em ``t_decision_utc`` (ordem de entrada preservada) e auditoria."""

    records: tuple[T, ...]
    t_decision_utc: datetime
    future_excluded: int
    max_effective_ts_utc: datetime | None
    flags: tuple[QualityFlag, ...]


def filter_asof(
    records: Iterable[T],
    *,
    t_decision_utc: datetime,
    effective_ts: Callable[[T], datetime],
    kickoff_utc: datetime | None = None,
) -> AsOfFilter[T]:
    """Filtro as-of genérico para entradas de modelos (resultados, métricas xG, contexto).

    Elegível ⇔ ``effective_ts(r) <= t_decision_utc``; os restantes são contados em
    ``future_excluded`` (flag ``FUTURE_EXCLUDED``) e nunca devolvidos. Com ``kickoff_utc`` (o
    jogo a decidir) exige também ``t_decision_utc < kickoff_utc``, e cada entrada mantida é
    reverificada com ``require_decision_window``: o padrão é ``effective <= t_decision < kickoff``.
    """
    t_dec = ensure_utc(t_decision_utc, field="t_decision_utc")
    kick = None if kickoff_utc is None else ensure_utc(kickoff_utc, field="kickoff_utc")
    if kick is not None and t_dec >= kick:
        raise CausalityViolationError(
            f"t_decision_utc {t_dec.isoformat()} não é anterior ao kickoff {kick.isoformat()}"
        )
    kept: list[T] = []
    newest: datetime | None = None
    excluded = 0
    for record in records:
        stamp = ensure_utc(effective_ts(record), field="effective_ts_utc")
        if stamp > t_dec:
            excluded += 1
            continue
        if kick is not None:
            require_decision_window(effective_ts_utc=stamp, t_decision_utc=t_dec, kickoff_utc=kick)
        kept.append(record)
        newest = stamp if newest is None or stamp > newest else newest
    return AsOfFilter(
        records=tuple(kept),
        t_decision_utc=t_dec,
        future_excluded=excluded,
        max_effective_ts_utc=newest,
        flags=(QualityFlag.FUTURE_EXCLUDED,) if excluded else (),
    )
