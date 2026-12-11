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
    # --- tempo e causalidade -------------------------------------------------------------
    # source_ts > fetched_at: o relógio da fonte está à frente; effective = source_ts (conservador).
    CLOCK_SKEW = "clock_skew"
    # effective_ts é um proxy documentado (histórico sem hora real de recolha).
    BACKFILL_PROXY_TS = "backfill_proxy_ts"
    # Havia registos com effective_ts > t_decision; foram ignorados (registo de auditoria).
    FUTURE_EXCLUDED = "future_excluded"
    # --- alinhamento as-of ---------------------------------------------------------------
    # O último registo elegível é mais velho do que max_staleness: não é usado.
    STALE = "stale"
    # Nenhum registo elegível para a chave pedida.
    MISSING = "missing"
    # t_decision >= kickoff: a chave já não admite decisões.
    AFTER_KICKOFF = "after_kickoff"
    # --- modelo ---------------------------------------------------------------------------
    # p_model indisponível: p_used cai explicitamente para p_market_fair.
    MODEL_MISSING = "model_missing"
    # --- fontes (fail-open controlado) ------------------------------------------------------
    SOURCE_UNAVAILABLE = "source_unavailable"
    CIRCUIT_OPEN = "circuit_open"
    RATE_LIMITED = "rate_limited"
    QUOTA_EXHAUSTED = "quota_exhausted"
    # A própria fonte declara que não consegue atualizar este preço (pode estar desatualizado).
    PROVIDER_STALE = "provider_stale"
