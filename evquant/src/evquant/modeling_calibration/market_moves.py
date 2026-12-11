"""Movimentos de linha pré-jogo (núcleo puro): Steam moves e proxy de Reverse Line Movement.

Entrada: as cotações pré-jogo (``OddsQuote``, sem fecho) de um mercado em várias casas. Só
entram as de ``t_decision − lookback_hours <= effective_ts <= t_decision < kickoff``
(:func:`~evquant.normalization_alignment.asof.filter_asof`); as posteriores são contadas
(``FUTURE_EXCLUDED``) e nunca vistas. Cada instantâneo é convertido em probabilidades justas
pela normalização multiplicativa (``(1/o_i)/Σ 1/o_j``): uma mudança só de margem, em que todas
as odds descem na mesma proporção, não move as probabilidades e nunca é um sinal.

Steam (por resultado ``i``), em cada casa sharp com pelo menos ``min_snapshots`` instantâneos:
o maior aumento ``Δ = p_fim − p_início`` da probabilidade justa entre dois instantâneos com no
máximo ``steam_max_minutes`` de distância que cumpra

* ``Δ >= steam_min_shift`` e a odd bruta de ``i`` desceu (rápido e real, não só margem);
* consistência ``>= min_consistency`` (fração de passos intermédios que não descem);

e o sinal exige ainda maioria estrita das casas sharp com série (corroboração) e que as casas
soft não tenham acompanhado: a mediana das suas variações no mesmo intervalo
``<= soft_lag_ratio · Δ`` (ou nenhuma casa soft com cotação antes do início).

RLM (proxy): no intervalo inteiro, a maioria das casas sharp sobe ``i`` pelo menos
``rlm_min_shift`` enquanto a mediana das casas soft desce ``i`` pelo menos ``rlm_min_shift``.
O RLM clássico compara a linha com a percentagem de apostas do público; sem esses dados (nenhuma
fonte gratuita confirmada) usa-se o consenso das casas soft, que seguem o dinheiro recreativo,
como substituto — por isso é um *proxy* e está documentado como tal.

Intensidade em [0, 1]: ``min(1, Δ/intensity_scale)·consistência·(1 − atraso soft)`` no Steam e
``min(1, (Δ_sharp − Δ_soft)/(2·intensity_scale))·consistência`` no RLM. Limiares e escala são
priors documentados (a calibrar contra o CLV). Sem I/O, sem relógio, sem estado global;
resultado determinístico (ordenações explícitas, desempates fixos).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from evquant.core_contracts.errors import CausalityViolationError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import (
    MOVES_VERSION,
    MarketKey,
    MarketMoves,
    MoveKind,
    MoveSignal,
    OddsQuote,
)
from evquant.core_contracts.timeutils import ensure_utc
from evquant.normalization_alignment.asof import filter_asof


@dataclass(frozen=True, slots=True)
class MovesConfig:
    """Limiares em pontos de probabilidade justa (0.02 = 2 p.p.)."""

    sharp_books: tuple[str, ...] = ("pinnacle",)
    lookback_hours: float = 24.0
    min_snapshots: int = 3
    steam_max_minutes: float = 60.0
    steam_min_shift: float = 0.02
    min_consistency: float = 0.75
    soft_lag_ratio: float = 0.5
    rlm_min_shift: float = 0.015
    intensity_scale: float = 0.06

    def __post_init__(self) -> None:
        if not self.sharp_books or len(set(self.sharp_books)) != len(self.sharp_books):
            raise ValueError(f"sharp_books não vazio e sem repetições: {self.sharp_books}")
        if self.min_snapshots < 2:
            raise ValueError("min_snapshots >= 2")
        positive = {
            "lookback_hours": self.lookback_hours,
            "steam_max_minutes": self.steam_max_minutes,
            "steam_min_shift": self.steam_min_shift,
            "rlm_min_shift": self.rlm_min_shift,
            "intensity_scale": self.intensity_scale,
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} tem de ser > 0, recebido {value!r}")
        for name, value in (
            ("min_consistency", self.min_consistency),
            ("soft_lag_ratio", self.soft_lag_ratio),
        ):
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} tem de estar em [0, 1], recebido {value!r}")


@dataclass(frozen=True, slots=True)
class _Snap:
    ts: datetime
    odds: tuple[float, ...]
    fair: tuple[float, ...]


@dataclass(frozen=True, slots=True)
class _Episode:
    start: datetime
    end: datetime
    shift: float
    consistency: float


def fair_probabilities(odds: Sequence[float]) -> tuple[float, ...]:
    """Normalização multiplicativa: ``(1/o_i)/Σ 1/o_j`` (soma sequencial, determinística)."""
    inverse = [1.0 / o for o in odds]
    total = 0.0
    for value in inverse:
        total += value
    return tuple(value / total for value in inverse)


def analyse_moves(
    quotes: Sequence[OddsQuote],
    *,
    match_id: str,
    market: MarketKey,
    kickoff_utc: datetime,
    t_decision_utc: datetime,
    config: MovesConfig | None = None,
) -> MarketMoves:
    """Steam/RLM de um mercado em ``t_decision_utc`` (``CausalityViolationError`` se
    ``t_decision >= kickoff``). Cotações de outros jogos/mercados e de fecho são ignoradas."""
    cfg = config or MovesConfig()
    t_dec = ensure_utc(t_decision_utc, field="t_decision_utc")
    kickoff = ensure_utc(kickoff_utc, field="kickoff_utc")
    if t_dec >= kickoff:
        raise CausalityViolationError(f"{match_id}: movimentos pedidos depois do kickoff")
    eligible = filter_asof(
        (q for q in quotes if q.match_id == match_id and q.market == market and not q.is_closing),
        t_decision_utc=t_dec,
        effective_ts=lambda q: q.effective_ts_utc,
        kickoff_utc=kickoff,
    )
    start = t_dec - timedelta(hours=cfg.lookback_hours)
    series = _series([q for q in eligible.records if q.effective_ts_utc >= start])
    sharp = sorted(b for b in cfg.sharp_books if len(series.get(b, ())) >= cfg.min_snapshots)
    soft = sorted(b for b in series if b not in cfg.sharp_books)
    snaps = [s for book in sorted(series) for s in series[book]]
    flags = list(eligible.flags)
    signals: list[MoveSignal] = []
    if not sharp:
        flags.append(QualityFlag.MOVES_INSUFFICIENT_DATA)
    else:
        for index, outcome in enumerate(market.outcomes):
            steam = _steam(index, outcome, series, sharp, soft, cfg)
            if steam is not None:
                signals.append(steam)
            rlm = _rlm(index, outcome, series, sharp, soft, cfg)
            if rlm is not None:
                signals.append(rlm)
    signals.sort(key=lambda s: (s.start_utc, s.kind.value, s.outcome))
    return MarketMoves(
        moves_version=MOVES_VERSION,
        t_decision_utc=t_dec,
        lookback_hours=float(cfg.lookback_hours),
        snapshots=len(snaps),
        sharp_books=tuple(sharp),
        soft_books=tuple(soft),
        first_ts_utc=min((s.ts for s in snaps), default=None),
        last_ts_utc=max((s.ts for s in snaps), default=None),
        signals=tuple(signals),
        flags=tuple(flags),
    )


# --------------------------------------------------------------------------- internos


def _series(quotes: Sequence[OddsQuote]) -> dict[str, list[_Snap]]:
    """Série por casa, ordenada; no mesmo instante vence a prioridade e depois a ingestão."""
    by_book: dict[str, dict[datetime, OddsQuote]] = {}
    ordered = sorted(
        quotes, key=lambda q: (q.book_id, q.effective_ts_utc, q.source_priority, q.ingestion_seq_id)
    )
    for quote in ordered:
        by_book.setdefault(quote.book_id, {})[quote.effective_ts_utc] = quote
    return {
        book: [
            _Snap(ts, tuple(float(o) for o in q.odds), fair_probabilities(q.odds))
            for ts, q in sorted(stamps.items())
        ]
        for book, stamps in sorted(by_book.items())
    }


def _consistency(snaps: Sequence[_Snap], index: int, first: int, last: int) -> float:
    steps = last - first
    up = sum(1 for k in range(first, last) if snaps[k + 1].fair[index] >= snaps[k].fair[index])
    return up / steps


def _book_steam(snaps: Sequence[_Snap], index: int, cfg: MovesConfig) -> _Episode | None:
    best: _Episode | None = None
    limit = timedelta(minutes=cfg.steam_max_minutes)
    for a in range(len(snaps)):
        for c in range(a + 1, len(snaps)):
            if snaps[c].ts - snaps[a].ts > limit:
                break
            shift = snaps[c].fair[index] - snaps[a].fair[index]
            if shift < cfg.steam_min_shift or snaps[c].odds[index] >= snaps[a].odds[index]:
                continue
            consistency = _consistency(snaps, index, a, c)
            if consistency < cfg.min_consistency:
                continue
            candidate = _Episode(snaps[a].ts, snaps[c].ts, shift, consistency)
            if best is None or (shift, candidate.end, candidate.start) > (
                best.shift,
                best.end,
                best.start,
            ):
                best = candidate
    return best


def _value_at(snaps: Sequence[_Snap], index: int, at: datetime) -> float | None:
    """Probabilidade justa do último instantâneo com ``ts <= at`` (as-of)."""
    value: float | None = None
    for snap in snaps:
        if snap.ts > at:
            break
        value = snap.fair[index]
    return value


def _median(values: Sequence[float]) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _mean(values: Sequence[float]) -> float:
    return math.fsum(values) / len(values)


def _majority(confirming: int, total: int) -> bool:
    return 2 * confirming > total


def _steam(
    index: int,
    outcome: str,
    series: dict[str, list[_Snap]],
    sharp: Sequence[str],
    soft: Sequence[str],
    cfg: MovesConfig,
) -> MoveSignal | None:
    episodes = {b: e for b in sharp if (e := _book_steam(series[b], index, cfg)) is not None}
    if not _majority(len(episodes), len(sharp)):
        return None
    start = min(e.start for e in episodes.values())
    end = max(e.end for e in episodes.values())
    shift = _mean([e.shift for e in episodes.values()])
    consistency = min(e.consistency for e in episodes.values())
    soft_shifts: list[float] = []
    for book in soft:
        before = _value_at(series[book], index, start)
        after = _value_at(series[book], index, end)
        if before is not None and after is not None:
            soft_shifts.append(after - before)
    soft_shift = _median(soft_shifts)
    if soft_shift is not None and soft_shift > cfg.soft_lag_ratio * shift:
        return None
    lag = 1.0 if soft_shift is None else 1.0 - min(1.0, max(0.0, soft_shift / shift))
    return MoveSignal(
        kind=MoveKind.STEAM,
        outcome=outcome,
        start_utc=start,
        end_utc=end,
        sharp_shift=min(1.0, shift),
        soft_shift=soft_shift,
        consistency=consistency,
        intensity=min(1.0, shift / cfg.intensity_scale) * consistency * lag,
        books=tuple(sorted(episodes)),
    )


def _rlm(
    index: int,
    outcome: str,
    series: dict[str, list[_Snap]],
    sharp: Sequence[str],
    soft: Sequence[str],
    cfg: MovesConfig,
) -> MoveSignal | None:
    moved = {
        b: series[b][-1].fair[index] - series[b][0].fair[index]
        for b in sharp
        if series[b][-1].fair[index] - series[b][0].fair[index] >= cfg.rlm_min_shift
    }
    if not _majority(len(moved), len(sharp)):
        return None
    soft_shift = _median(
        [series[b][-1].fair[index] - series[b][0].fair[index] for b in soft if len(series[b]) >= 2]
    )
    if soft_shift is None or soft_shift > -cfg.rlm_min_shift:
        return None
    shift = _mean(list(moved.values()))
    consistency = min(_consistency(series[b], index, 0, len(series[b]) - 1) for b in moved)
    return MoveSignal(
        kind=MoveKind.RLM,
        outcome=outcome,
        start_utc=min(series[b][0].ts for b in moved),
        end_utc=max(series[b][-1].ts for b in moved),
        sharp_shift=min(1.0, shift),
        soft_shift=soft_shift,
        consistency=consistency,
        intensity=min(1.0, (shift - soft_shift) / (2.0 * cfg.intensity_scale)) * consistency,
        books=tuple(sorted(moved)),
    )
