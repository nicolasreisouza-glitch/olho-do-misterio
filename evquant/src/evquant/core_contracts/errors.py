"""Exceções tipadas da política fail-closed."""

from __future__ import annotations


class QuantError(Exception):
    """Raiz de todas as exceções de domínio do evquant."""


class InvalidOddsError(QuantError, ValueError):
    """Odds decimais inválidas: <= 1.0, NaN, Inf, vazias, forma ou tipo errado."""


class InvalidProbabilityError(QuantError, ValueError):
    """Probabilidade não finita ou fora do intervalo aberto (0, 1)."""


class InvalidRiskConfigError(QuantError, ValueError):
    """Configuração de risco/banca inválida (frações, tetos ou correlações)."""


class InvalidPortfolioError(QuantError, ValueError):
    """Conjunto de candidatos incoerente (ids vazios/duplicados, formas incompatíveis)."""


class DevigNumericalError(QuantError, ArithmeticError):
    """De-vigging numericamente degenerado mesmo após o fallback determinístico."""
