"""Validação numérica fail-closed partilhada por todas as camadas (funções puras)."""

from __future__ import annotations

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
