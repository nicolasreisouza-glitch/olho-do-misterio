"""De-vigging de mercados de odds decimais — núcleo funcional puro.

Notação: o_i odd decimal, π_i = 1/o_i probabilidade implícita, B = Σ π_i (booksum),
overround = B − 1.

Métodos
-------
* Shin (1992, 1993): fração z ∈ [0, 1) de apostadores com informação privilegiada.
      p_i(z) = (√(z² + 4(1 − z)·a_i) − z) / (2(1 − z)),   a_i = π_i² / B
  com z tal que Σ p_i(z) = 1. Implementado na forma racionalizada equivalente
      p_i(z) = 2·a_i / (z + √(z² + 4(1 − z)·a_i))
  que não sofre cancelamento catastrófico com z → 1 e é contínua em z = 1 (p_i(1) = a_i).
  f(z) = Σ p_i(z) − 1 é estritamente decrescente em [0, 1] (a_i < 1), com f(0) = √B − 1 > 0
  quando B > 1 e f(1) = Σ π_i²/B − 1 < 0 sempre: a raiz é única e está em (0, 1).
* Power: p_i = π_i^k, k > 0 tal que Σ π_i^k = 1. g(k) = Σ π_i^k − 1 é estritamente
  decrescente; o intervalo [k_lo, k_hi] = [½·ln n / ln o_max, 2·ln n / ln o_min] garante
  g(k_lo) ≥ √n − 1 > 0 e g(k_hi) ≤ 1/n − 1 < 0 — bracketing analítico, sem expansão iterativa.
  Funciona também com B ≤ 1 (k ≤ 1), registando NON_POSITIVE_MARGIN.
* Multiplicativo: p_i = π_i / B — fallback determinístico.

Política de falha
-----------------
* fail-closed: odds inválidas -> InvalidOddsError; resultado degenerado mesmo após fallback
  (alguma p ∉ (0, 1)) -> DevigNumericalError.
* fallback determinístico: erro/não convergência do otimizador, raiz fora do domínio,
  resíduo Σp − 1 acima da tolerância, ou B ≤ 1 no Shin (z teria de ser < 0)
  -> multiplicativo, registado em ``DevigResult.flags``.

Sem I/O, sem relógio, sem estado global mutável.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy import optimize

from evquant.core_contracts.errors import DevigNumericalError
from evquant.core_contracts.numeric import as_decimal_odds
from evquant.core_contracts.quality import QualityFlag

# Tolerância do resíduo |Σp − 1| antes da renormalização final (verificação de convergência).
SUM_TOLERANCE: Final[float] = 1e-9
_SOLVER_XTOL: Final[float] = 1e-15
_SOLVER_MAXITER: Final[int] = 200


class DevigMethod(StrEnum):
    SHIN = "shin"
    POWER = "power"
    MULTIPLICATIVE = "multiplicative"


@dataclass(frozen=True, slots=True, eq=False)
class DevigResult:
    """Resultado auditável de um de-vigging.

    ``probabilities`` é só-de-leitura, soma 1 e cada p_i ∈ (0, 1).
    ``parameter`` é z (Shin), k (Power) ou None (multiplicativo).
    """

    probabilities: NDArray[np.float64]
    requested_method: DevigMethod
    method_used: DevigMethod
    parameter: float | None
    booksum: float
    solver_iterations: int
    flags: frozenset[QualityFlag]

    @property
    def overround(self) -> float:
        return self.booksum - 1.0

    @property
    def used_fallback(self) -> bool:
        return self.method_used is not self.requested_method


def validate_decimal_odds(odds: ArrayLike) -> NDArray[np.float64]:
    """Vetor 1-D com >= 2 odds decimais finitas e > 1.0 (cópia; fail-closed)."""
    return as_decimal_odds(odds, min_size=2)


def devig_multiplicative(odds: ArrayLike) -> DevigResult:
    return _multiplicative(validate_decimal_odds(odds), DevigMethod.MULTIPLICATIVE, frozenset())


def devig_shin(odds: ArrayLike) -> DevigResult:
    """Shin para n >= 2 resultados (concebido para 1X2; em n = 2 coincide com o aditivo)."""
    return _shin(validate_decimal_odds(odds))


def devig_power(odds: ArrayLike) -> DevigResult:
    """Power para n >= 2 resultados (concebido para mercados binários: O/U, AH, DNB)."""
    return _power(validate_decimal_odds(odds))


def devig(odds: ArrayLike, method: DevigMethod | None = None) -> DevigResult:
    """Despacho: por omissão Power para n = 2 e Shin para n >= 3."""
    o = validate_decimal_odds(odds)
    chosen = method
    if chosen is None:
        chosen = DevigMethod.POWER if o.size == 2 else DevigMethod.SHIN
    if chosen is DevigMethod.SHIN:
        return _shin(o)
    if chosen is DevigMethod.POWER:
        return _power(o)
    return _multiplicative(o, DevigMethod.MULTIPLICATIVE, frozenset())


def shin_probabilities(z: float, odds: ArrayLike) -> NDArray[np.float64]:
    """p_i(z) do modelo de Shin para um z ∈ [0, 1] dado (sem impor Σp = 1)."""
    if not (math.isfinite(z) and 0.0 <= z <= 1.0):
        raise ValueError(f"z tem de estar em [0, 1], recebido {z!r}")
    pi = 1.0 / validate_decimal_odds(odds)
    return _shin_raw(z, pi * pi / float(np.sum(pi)))


# --------------------------------------------------------------------------- internos


def _shin_raw(z: float, a: NDArray[np.float64]) -> NDArray[np.float64]:
    out: NDArray[np.float64] = 2.0 * a / (z + np.sqrt(z * z + 4.0 * (1.0 - z) * a))
    return out


def _shin(o: NDArray[np.float64]) -> DevigResult:
    pi = 1.0 / o
    booksum = float(np.sum(pi))
    if booksum <= 1.0:
        # Shin exige z >= 0; com B <= 1 a raiz seria negativa -> multiplicativo.
        return _multiplicative(o, DevigMethod.SHIN, frozenset())
    a = pi * pi / booksum

    def excess(z: float) -> float:
        return float(np.sum(_shin_raw(z, a))) - 1.0

    if excess(0.0) <= 0.0:
        # B > 1 por arredondamento mas margem numericamente nula: z = 0 ≡ multiplicativo.
        return _multiplicative(o, DevigMethod.SHIN, frozenset({QualityFlag.NON_POSITIVE_MARGIN}))

    solved = _solve_root(excess, 0.0, 1.0)
    if solved is None or not (0.0 <= solved[0] < 1.0):
        return _multiplicative(o, DevigMethod.SHIN, frozenset({QualityFlag.DEVIG_SOLVER_FAILED}))
    z, iterations = solved
    p = _finalize(_shin_raw(z, a))
    if p is None:
        return _multiplicative(o, DevigMethod.SHIN, frozenset({QualityFlag.DEVIG_SOLVER_FAILED}))
    return DevigResult(
        probabilities=p,
        requested_method=DevigMethod.SHIN,
        method_used=DevigMethod.SHIN,
        parameter=z,
        booksum=booksum,
        solver_iterations=iterations,
        flags=frozenset(),
    )


def _power(o: NDArray[np.float64]) -> DevigResult:
    # log1p(o − 1) é exato para o ∈ (1, 2] (o − 1 sem erro de arredondamento, Sterbenz).
    log_pi = -np.log1p(o - 1.0)
    booksum = float(np.sum(1.0 / o))
    base_flags: frozenset[QualityFlag] = (
        frozenset({QualityFlag.NON_POSITIVE_MARGIN}) if booksum <= 1.0 else frozenset()
    )

    def excess(k: float) -> float:
        return float(np.sum(np.exp(k * log_pi))) - 1.0

    ln_n = math.log(o.size)
    k_lo = 0.5 * ln_n / float(np.max(-log_pi))
    k_hi = 2.0 * ln_n / float(np.min(-log_pi))

    solved = _solve_root(excess, k_lo, k_hi)
    if solved is None or not (solved[0] > 0.0 and math.isfinite(solved[0])):
        return _multiplicative(o, DevigMethod.POWER, base_flags | {QualityFlag.DEVIG_SOLVER_FAILED})
    k, iterations = solved
    p = _finalize(np.exp(k * log_pi))
    if p is None:
        return _multiplicative(o, DevigMethod.POWER, base_flags | {QualityFlag.DEVIG_SOLVER_FAILED})
    return DevigResult(
        probabilities=p,
        requested_method=DevigMethod.POWER,
        method_used=DevigMethod.POWER,
        parameter=k,
        booksum=booksum,
        solver_iterations=iterations,
        flags=base_flags,
    )


def _multiplicative(
    o: NDArray[np.float64], requested: DevigMethod, flags: frozenset[QualityFlag]
) -> DevigResult:
    pi = 1.0 / o
    booksum = float(np.sum(pi))
    p = _finalize(pi, check_residual=False)
    if p is None:
        raise DevigNumericalError(
            f"de-vigging degenerado (alguma p ∉ (0, 1)) para odds={o.tolist()}"
        )
    out = set(flags)
    if booksum <= 1.0:
        out.add(QualityFlag.NON_POSITIVE_MARGIN)
    if requested is not DevigMethod.MULTIPLICATIVE:
        out.add(QualityFlag.DEVIG_FALLBACK_MULTIPLICATIVE)
    return DevigResult(
        probabilities=p,
        requested_method=requested,
        method_used=DevigMethod.MULTIPLICATIVE,
        parameter=None,
        booksum=booksum,
        solver_iterations=0,
        flags=frozenset(out),
    )


def _finalize(
    raw: NDArray[np.float64], *, check_residual: bool = True
) -> NDArray[np.float64] | None:
    """Verifica resíduo, renormaliza (remove erro ~1e-15) e valida p ∈ (0, 1).

    Devolve None se degenerado, para o chamador aplicar o fallback.
    """
    total = float(np.sum(raw))
    if not math.isfinite(total) or total <= 0.0:
        return None
    if check_residual and abs(total - 1.0) > SUM_TOLERANCE:
        return None
    p: NDArray[np.float64] = raw / total
    if not bool(np.all(np.isfinite(p) & (p > 0.0) & (p < 1.0))):
        return None
    p.flags.writeable = False
    return p


def _solve_root(f: Callable[[float], float], lo: float, hi: float) -> tuple[float, int] | None:
    """brentq com verificação explícita de convergência; None em qualquer falha."""
    try:
        root, info = optimize.brentq(
            f,
            lo,
            hi,
            xtol=_SOLVER_XTOL,
            maxiter=_SOLVER_MAXITER,
            full_output=True,
            disp=False,
        )
    except (ValueError, RuntimeError, ArithmeticError):
        return None
    if not bool(info.converged):
        return None
    x = float(root)
    if not math.isfinite(x):
        return None
    return x, int(info.iterations)
