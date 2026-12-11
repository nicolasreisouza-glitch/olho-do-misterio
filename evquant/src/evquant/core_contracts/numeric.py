"""Validação numérica fail-closed partilhada por todas as camadas (funções puras)."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import ArrayLike, NDArray

from evquant.core_contracts.errors import InvalidOddsError, InvalidProbabilityError


def _as_float_vector(values: ArrayLike, what: str) -> NDArray[np.float64]:
    """Cópia 1-D float64 (escalares viram vetor de 1). Nunca devolve um alias da entrada."""
    try:
        arr = np.atleast_1d(np.array(values, dtype=np.float64))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{what}: não convertível para float64 ({exc})") from exc
    if arr.ndim != 1:
        raise ValueError(f"{what}: esperado vetor 1-D, recebido ndim={arr.ndim}")
    return arr


def as_decimal_odds(values: ArrayLike, *, min_size: int = 1) -> NDArray[np.float64]:
    """Odds decimais finitas e estritamente > 1.0, com pelo menos ``min_size`` elementos."""
    try:
        arr = _as_float_vector(values, "odds")
    except ValueError as exc:
        raise InvalidOddsError(str(exc)) from exc
    if arr.size < min_size:
        raise InvalidOddsError(f"odds: esperado >= {min_size} elementos, recebido {arr.size}")
    if not bool(np.all(np.isfinite(arr))):
        raise InvalidOddsError(f"odds contêm NaN ou Inf: {arr.tolist()}")
    if bool(np.any(arr <= 1.0)):
        raise InvalidOddsError(f"odds decimais têm de ser > 1.0: {arr.tolist()}")
    return arr


def as_open_probabilities(values: ArrayLike, *, min_size: int = 1) -> NDArray[np.float64]:
    """Probabilidades finitas no intervalo aberto (0, 1)."""
    try:
        arr = _as_float_vector(values, "probabilidades")
    except ValueError as exc:
        raise InvalidProbabilityError(str(exc)) from exc
    if arr.size < min_size:
        raise InvalidProbabilityError(
            f"probabilidades: esperado >= {min_size} elementos, recebido {arr.size}"
        )
    if not bool(np.all(np.isfinite(arr))):
        raise InvalidProbabilityError(f"probabilidades contêm NaN ou Inf: {arr.tolist()}")
    if bool(np.any((arr <= 0.0) | (arr >= 1.0))):
        raise InvalidProbabilityError(f"probabilidades fora de (0, 1): {arr.tolist()}")
    return arr


def logarithmic_pool(p_a: ArrayLike, p_b: ArrayLike, weight: float) -> tuple[float, ...]:
    """Pool logarítmico p_i ∝ a_i^w · b_i^(1−w) (em duas vias: média ponderada de logits).

    ``w = 0`` devolve ``b`` e ``w = 1`` devolve ``a`` exatamente. Operações e somas sequenciais
    na ordem dos resultados, como ``logPool`` em ``app/quant.js``.
    """
    a = as_open_probabilities(p_a, min_size=2)
    b = as_open_probabilities(p_b, min_size=2)
    if a.size != b.size:
        raise InvalidProbabilityError(f"pool: tamanhos diferentes {a.size} e {b.size}")
    if isinstance(weight, bool) or not isinstance(weight, int | float):
        raise InvalidProbabilityError(f"pool: peso tem de ser real, recebido {weight!r}")
    w = float(weight)
    if not (math.isfinite(w) and 0.0 <= w <= 1.0):
        raise InvalidProbabilityError(f"pool: peso fora de [0, 1]: {weight!r}")
    first = [float(v) for v in a.tolist()]
    second = [float(v) for v in b.tolist()]
    if w == 0.0:
        return tuple(second)
    if w == 1.0:
        return tuple(first)
    logs = [w * math.log(x) + (1.0 - w) * math.log(y) for x, y in zip(first, second, strict=True)]
    top = max(logs)
    expo = [math.exp(v - top) for v in logs]
    total = 0.0
    for v in expo:
        total += v
    return tuple(v / total for v in expo)
