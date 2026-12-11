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
    # --- modelos (Marco 2) ------------------------------------------------------------------
    # O otimizador não convergiu ou devolveu um ajuste numericamente inválido.
    MODEL_NOT_CONVERGED = "model_not_converged"
    # Ajuste substituído pelo último ajuste válido anterior (fallback determinístico).
    MODEL_FALLBACK_PREVIOUS = "model_fallback_previous"
    # Ajuste substituído pela solução estável documentada (forças nulas, médias da liga).
    MODEL_FALLBACK_PRIOR = "model_fallback_prior"
    # Histórico abaixo do mínimo (jogos ou peso efetivo) para a liga ou para uma equipa.
    INSUFFICIENT_HISTORY = "insufficient_history"
    # npxG em falta em jogos elegíveis: a força xG foi degradada ou não existe.
    XG_MISSING = "xg_missing"
    # xGOT em falta em jogos elegíveis: o termo de finalização foi omitido nesses jogos.
    XGOT_MISSING = "xgot_missing"
    # Massa fora da grelha de golos acima da tolerância antes da renormalização.
    SCORE_TAIL_TRUNCATED = "score_tail_truncated"
    # Peso nulo no modelo: o p_model final é exatamente p_market_fair.
    BLEND_MARKET_ONLY = "blend_market_only"
    # Sem desempenho fora da amostra suficiente para dar peso pleno ao modelo.
    OOS_INSUFFICIENT = "oos_insufficient"
    # --- risco ----------------------------------------------------------------------------
    # Kelly binário numa linha de quarto (meio ganho/meio perdido): aproximação, não E[log] exato.
    KELLY_BINARY_APPROX = "kelly_binary_approx"
    # --- modelo (cont.) -------------------------------------------------------------------
    # ρ do ajuste projetado para a região em que τ > 0 com o (λ, μ) deste jogo.
    RHO_CLAMPED = "rho_clamped"
    # --- contexto e mercado (Entrega 2B) ------------------------------------------------------
    # Onze inicial ainda não publicado: as ausências vêm só de lesões/castigos (OUT/DOUBTFUL).
    LINEUP_UNCONFIRMED = "lineup_unconfirmed"
    # Sem minutos/contribuição ofensiva suficientes dos jogadores: ausências não ponderadas.
    PLAYER_DATA_MISSING = "player_data_missing"
    # O calendário não cobre todas as competições ou toda a janela: fadiga subestimada.
    CONTEXT_WINDOW_INCOMPLETE = "context_window_incomplete"
    # Sem coordenadas dos estádios: a distância da viagem é desconhecida (penalização 0).
    TRAVEL_UNKNOWN = "travel_unknown"
    # Série pré-jogo curta demais para detetar Steam/RLM ("sem sinais" ≠ "sem movimento").
    MOVES_INSUFFICIENT_DATA = "moves_insufficient_data"
