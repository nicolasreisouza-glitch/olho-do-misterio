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


class NaiveDatetimeError(QuantError, ValueError):
    """``datetime`` sem ``tzinfo`` (naive) ou de tipo errado: proibido em todo o sistema."""


class CausalityViolationError(QuantError):
    """Violação de ``effective_ts <= t_decision < kickoff`` ou de ``closing_ts <= kickoff``.

    Não herda de ``ValueError`` de propósito: o pydantic converte ``ValueError`` em
    ``ValidationError`` (que os adaptadores tratam como "linha recusada"). Uma fuga de
    informação futura nunca pode ser confundida com um dado mal formatado: propaga sempre.
    """


class ConfigurationError(QuantError, ValueError):
    """Configuração de ingestão, normalização ou fonte inválida ou incoerente."""


class CanonicalMappingError(QuantError, LookupError):
    """Alias desconhecido, ambíguo ou em colisão no mapeamento canónico."""


class SourcePayloadError(QuantError, ValueError):
    """Resposta de uma fonte externa ilegível como um todo (formato ou cabeçalho em falta)."""


class SourceUnavailableError(QuantError, ConnectionError):
    """Falha de transporte sem resposta HTTP (DNS, ligação, timeout)."""


class StorageIntegrityError(QuantError, RuntimeError):
    """Violação de integridade do armazenamento (WAL indisponível, esquema, append-only)."""


class CircuitOpenError(QuantError, RuntimeError):
    """Pedido emitido com o circuit breaker a recusar pedidos (erro de protocolo do chamador)."""


class AlignmentAmbiguityError(QuantError, ValueError):
    """Dois registos empatados em (effective_ts, prioridade, seq) com valores diferentes."""


class SettlementError(QuantError, ValueError):
    """Liquidação ou CLV impossível: seleção fora do mercado, golos inválidos, linha de fecho
    diferente da apostada ou distribuição de resultados mal formada."""


class FeedFormatError(QuantError, ValueError):
    """Ficheiro ``mesa-feed/1`` ilegível como um todo (JSON/CSV, versão ou cabeçalho)."""


class ModelFitError(QuantError, ArithmeticError):
    """Modelo impossível de ajustar ou de avaliar mesmo após o fallback (sem dados elegíveis,
    intensidades não finitas, τ ≤ 0 na matriz de golos ou distribuição mal formada)."""
