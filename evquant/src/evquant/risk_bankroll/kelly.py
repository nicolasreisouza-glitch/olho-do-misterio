"""Kelly fracionado com tetos e redução por correlação — núcleo funcional puro.

Aposta binária (ganha b = o − 1 por unidade, ou perde a unidade):
    f* = max(0, (b·p − q) / b) = max(0, EV / b),   q = 1 − p,  EV = p·o − 1
f* maximiza E[log(1 + f·X)] e verifica 0 <= f* <= p.

Pipeline determinístico de ``size_stakes`` (todas as frações são da banca atual; 0.02 = 2 %):
  1. f_frac  = α · f*
  2. c_i     = min_s 1 / (1 + (n_s − 1)·ρ_s),  s ∈ {evento, jornada, direção}
               n_s = nº de apostas com f* > 0 no mesmo grupo do âmbito s.
               Derivação: Kelly multivariado na aproximação gaussiana f = Σ⁻¹μ; para n apostas
               equicorrelacionadas (ρ) com igual μ e σ², Σ⁻¹·1 = 1/(σ²(1 + (n − 1)ρ))·1.
               Usa-se o mínimo (âmbito mais restritivo) e não o produto, para não penalizar
               duas vezes a mesma dependência (o evento está contido na jornada).
  3. stake   = min(f_frac · c, max_stake_pct)
  4. teto por evento: se Σ stake no evento > max_event_pct, escala proporcional do grupo.
  5. teto por jornada: idem com max_round_pct (escalas <= 1 preservam os tetos anteriores).

Âmbito: só liquidação binária (ganha/perde). Linhas com push/void/half-win/half-loss
(AH ±0.25/±0.75, DNB) exigem Kelly generalizado multi-resultado (maximização numérica de
E[log]) — previsto no Marco 3, não aproximado aqui.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
from numpy.typing import ArrayLike, NDArray

from evquant.core_contracts.errors import (
    InvalidPortfolioError,
    InvalidRiskConfigError,
)
from evquant.core_contracts.numeric import as_decimal_odds, as_open_probabilities


class StakeAdjustment(StrEnum):
    NO_EDGE = "no_edge"
    CORRELATION_REDUCED = "correlation_reduced"
    CAPPED_BET = "capped_bet"
    CAPPED_EVENT = "capped_event"
    CAPPED_ROUND = "capped_round"


@dataclass(frozen=True, slots=True)
class KellyConfig:
    """Parâmetros de risco. Frações da banca em [0, 1] (0.02 = 2 %), nunca percentagens.

    Por omissão: Quarter-Kelly, 2 % por aposta, 3 % por evento (premissas do pedido);
    10 % por jornada e ρ = (0.50, 0.05, 0.20) são premissas a calibrar no Marco 3 com a
    correlação empírica dos resíduos de P&L em walk-forward.
    """

    alpha: float = 0.25
    max_stake_pct: float = 0.02
    max_event_pct: float = 0.03
    max_round_pct: float = 0.10
    rho_event: float = 0.50
    rho_round: float = 0.05
    rho_direction: float = 0.20

    def __post_init__(self) -> None:
        fields: tuple[tuple[str, object], ...] = (
            ("alpha", self.alpha),
            ("max_stake_pct", self.max_stake_pct),
            ("max_event_pct", self.max_event_pct),
            ("max_round_pct", self.max_round_pct),
            ("rho_event", self.rho_event),
            ("rho_round", self.rho_round),
            ("rho_direction", self.rho_direction),
        )
        for name, value in fields:
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
            ):
                raise InvalidRiskConfigError(
                    f"{name} tem de ser um real finito, recebido {value!r}"
                )
        if not 0.0 < self.alpha <= 1.0:
            raise InvalidRiskConfigError(f"alpha tem de estar em (0, 1], recebido {self.alpha}")
        if not (0.0 < self.max_stake_pct <= self.max_event_pct <= self.max_round_pct <= 1.0):
            raise InvalidRiskConfigError(
                "exige-se 0 < max_stake_pct <= max_event_pct <= max_round_pct <= 1 "
                f"(frações), recebido {self.max_stake_pct}, {self.max_event_pct}, "
                f"{self.max_round_pct}"
            )
        for name, rho in (
            ("rho_event", self.rho_event),
            ("rho_round", self.rho_round),
            ("rho_direction", self.rho_direction),
        ):
            if not 0.0 <= rho <= 1.0:
                raise InvalidRiskConfigError(f"{name} tem de estar em [0, 1], recebido {rho}")


@dataclass(frozen=True, slots=True)
class BetCandidate:
    """Candidato a aposta binária. ``round_id`` = jornada/competição;
    ``direction_key`` agrupa exposição direcional comum (ex.: "OVER@EPL-R14")."""

    bet_id: str
    event_id: str
    round_id: str
    p_model: float
    odds_exec: float
    direction_key: str | None = None

    def __post_init__(self) -> None:
        for name, value in (
            ("bet_id", self.bet_id),
            ("event_id", self.event_id),
            ("round_id", self.round_id),
        ):
            if not isinstance(value, str) or not value:
                raise InvalidPortfolioError(f"{name} tem de ser str não vazia, recebido {value!r}")
        if self.direction_key is not None and (
            not isinstance(self.direction_key, str) or not self.direction_key
        ):
            raise InvalidPortfolioError(
                f"direction_key tem de ser None ou str não vazia, recebido {self.direction_key!r}"
            )
        as_open_probabilities(self.p_model)
        as_decimal_odds(self.odds_exec)


@dataclass(frozen=True, slots=True)
class StakeDecision:
    bet_id: str
    expected_value: float
    kelly_full: float
    kelly_fractional: float
    correlation_factor: float
    stake_pct: float
    adjustments: frozenset[StakeAdjustment]


def expected_value(p_model: ArrayLike, odds_exec: ArrayLike) -> NDArray[np.float64]:
    """EV por unidade apostada: p·o − 1."""
    p, o = _validated_pair(p_model, odds_exec)
    ev: NDArray[np.float64] = p * o - 1.0
    return ev


def full_kelly(p_model: ArrayLike, odds_exec: ArrayLike) -> NDArray[np.float64]:
    """f* = max(0, p − q/b), vetorizado. b = o − 1 > 0 garantido pela validação."""
    p, o = _validated_pair(p_model, odds_exec)
    b = o - 1.0
    f: NDArray[np.float64] = np.maximum(p - (1.0 - p) / b, 0.0)
    return f


def correlation_factor(n_correlated: int, rho: float) -> float:
    """1 / (1 + (n − 1)·ρ) para n >= 1 apostas equicorrelacionadas."""
    if n_correlated < 1:
        raise InvalidPortfolioError(f"n_correlated tem de ser >= 1, recebido {n_correlated}")
    if not (math.isfinite(rho) and 0.0 <= rho <= 1.0):
        raise InvalidRiskConfigError(f"rho tem de estar em [0, 1], recebido {rho}")
    return 1.0 / (1.0 + (n_correlated - 1) * rho)


def size_stakes(
    candidates: Sequence[BetCandidate], config: KellyConfig
) -> tuple[StakeDecision, ...]:
    """Dimensiona stakes (frações da banca); devolve na ordem de entrada.

    O cálculo corre numa ordem canónica (por ``bet_id``), pelo que o resultado é
    bit-a-bit independente da ordem dos candidatos (somas de grupo em vírgula flutuante
    não são associativas) — requisito para replay determinístico.
    """
    if not candidates:
        return ()
    ids = [c.bet_id for c in candidates]
    if len(set(ids)) != len(ids):
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        raise InvalidPortfolioError(f"bet_id duplicado: {dupes}")
    canonical = sorted(candidates, key=lambda c: c.bet_id)
    by_bet = {d.bet_id: d for d in _size_canonical(canonical, config)}
    return tuple(by_bet[c.bet_id] for c in candidates)


def _size_canonical(candidates: Sequence[BetCandidate], config: KellyConfig) -> list[StakeDecision]:
    p = np.array([c.p_model for c in candidates], dtype=np.float64)
    o = np.array([c.odds_exec for c in candidates], dtype=np.float64)
    ev = expected_value(p, o)
    f_full = full_kelly(p, o)
    f_frac = config.alpha * f_full
    active = f_frac > 0.0

    event_idx = _group_index([c.event_id for c in candidates])
    round_idx = _group_index([c.round_id for c in candidates])
    corr = np.minimum(
        _group_correlation(event_idx, active, config.rho_event),
        _group_correlation(round_idx, active, config.rho_round),
    )
    has_dir = np.array([c.direction_key is not None for c in candidates], dtype=np.bool_)
    if bool(np.any(has_dir)):
        # "" só aparece nos que não têm direção, e esses ficam com fator 1 pela máscara.
        dir_idx = _group_index([c.direction_key or "" for c in candidates])
        dir_corr = _group_correlation(dir_idx, active & has_dir, config.rho_direction)
        corr = np.minimum(corr, np.where(has_dir, dir_corr, 1.0))
    corr = np.where(active, corr, 1.0)

    stake = f_frac * corr
    capped_bet = stake > config.max_stake_pct
    stake = np.minimum(stake, config.max_stake_pct)
    stake, capped_event = _apply_group_cap(stake, event_idx, config.max_event_pct)
    stake, capped_round = _apply_group_cap(stake, round_idx, config.max_round_pct)

    decisions: list[StakeDecision] = []
    for i, cand in enumerate(candidates):
        adj: set[StakeAdjustment] = set()
        if not active[i]:
            adj.add(StakeAdjustment.NO_EDGE)
        if active[i] and corr[i] < 1.0:
            adj.add(StakeAdjustment.CORRELATION_REDUCED)
        if capped_bet[i]:
            adj.add(StakeAdjustment.CAPPED_BET)
        if capped_event[i]:
            adj.add(StakeAdjustment.CAPPED_EVENT)
        if capped_round[i]:
            adj.add(StakeAdjustment.CAPPED_ROUND)
        decisions.append(
            StakeDecision(
                bet_id=cand.bet_id,
                expected_value=float(ev[i]),
                kelly_full=float(f_full[i]),
                kelly_fractional=float(f_frac[i]),
                correlation_factor=float(corr[i]),
                stake_pct=float(stake[i]),
                adjustments=frozenset(adj),
            )
        )
    return decisions


# --------------------------------------------------------------------------- internos


def _validated_pair(
    p_model: ArrayLike, odds_exec: ArrayLike
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    p = as_open_probabilities(p_model)
    o = as_decimal_odds(odds_exec)
    if p.shape != o.shape:
        raise InvalidPortfolioError(f"formas incompatíveis: p{p.shape} vs odds{o.shape}")
    return p, o


def _group_index(keys: Sequence[str]) -> NDArray[np.intp]:
    """Índice de grupo determinístico (ordem lexicográfica das chaves)."""
    _, inverse = np.unique(np.asarray(keys, dtype=np.str_), return_inverse=True)
    idx: NDArray[np.intp] = inverse.astype(np.intp, copy=False).reshape(-1)
    return idx


def _group_correlation(
    idx: NDArray[np.intp], active: NDArray[np.bool_], rho: float
) -> NDArray[np.float64]:
    n_active = np.bincount(idx, weights=active.astype(np.float64))[idx]
    factor: NDArray[np.float64] = 1.0 / (1.0 + np.maximum(n_active - 1.0, 0.0) * rho)
    return factor


def _apply_group_cap(
    stake: NDArray[np.float64], idx: NDArray[np.intp], cap: float
) -> tuple[NDArray[np.float64], NDArray[np.bool_]]:
    totals = np.bincount(idx, weights=stake)
    scale = np.ones_like(totals)
    over = totals > cap
    scale[over] = cap / totals[over]
    per_bet = scale[idx]
    scaled: NDArray[np.float64] = stake * per_bet
    capped: NDArray[np.bool_] = (per_bet < 1.0) & (stake > 0.0)
    return scaled, capped
