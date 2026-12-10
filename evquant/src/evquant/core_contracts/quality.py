"""Flags de qualidade (política fail-open controlada: degradar e registar, nunca inventar)."""

from __future__ import annotations

from enum import StrEnum


class QualityFlag(StrEnum):
    # Mercado sem margem positiva (booksum <= 1): best-price compósito ou erro de cotação.
    NON_POSITIVE_MARGIN = "non_positive_margin"
    # O otimizador não convergiu, levantou exceção ou devolveu raiz inválida.
    DEVIG_SOLVER_FAILED = "devig_solver_failed"
    # O método pedido foi substituído pelo de-vigging multiplicativo.
    DEVIG_FALLBACK_MULTIPLICATIVE = "devig_fallback_multiplicative"
