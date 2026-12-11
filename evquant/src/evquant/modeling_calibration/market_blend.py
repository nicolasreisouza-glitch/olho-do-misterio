"""Combinação modelo/mercado: ``p_model`` final = pool logarítmico de ``p_model_raw`` e
``p_market_fair`` com peso ``w(τ, frescura, desempenho OOS)``.

Pool (:func:`evquant.core_contracts.numeric.logarithmic_pool`)
    p_i ∝ p_model_raw,i^w · p_market_fair,i^(1−w); em duas vias é a média ponderada dos logits.
    w = 0 devolve exatamente p_market_fair (``BLEND_MARKET_ONLY``).

Peso (bayesiano, por precisões de duas fontes ruidosas da mesma probabilidade)
    π_modelo  = π₀_modelo  · s_OOS · ½^(idade do modelo / meia-vida do modelo)
    π_mercado = π₀_mercado · (1 + σ·exp(−τ/τ_escala)) · ½^(idade da cotação / meia-vida)
    w = min(w_max, π_modelo / (π_modelo + π_mercado))

    τ = horas até ao kickoff: o mercado sharp afina perto do jogo, logo ganha precisão.
    idade do modelo = t_decision − instante de informação do ajuste; idade da cotação =
    t_decision − effective_ts da referência sharp (frescura).

Desempenho fora da amostra (OOS, só jogos já liquidados em t_decision)
    Δ = LL_mercado − LL_modelo (log-loss médio por jogo nos mesmos jogos; Δ > 0: modelo melhor)
    s_OOS = n/(n + n₀) · min(s_max, exp(κ·Δ))
    Sem evidência (n = 0) o peso é 0: o modelo só ganha voz depois de provar fora da amostra.
    n < ``oos_min_matches`` marca ``OOS_INSUFFICIENT`` (o encolhimento n/(n + n₀) já reduz w).

Modelo não fiável para o jogo (``MODEL_FALLBACK_PRIOR`` ou ``INSUFFICIENT_HISTORY`` nas flags
do modelo): π_modelo = 0, logo w = 0 e ``BLEND_MARKET_ONLY``.

Sem I/O, sem relógio, sem estado global mutável.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Final

from evquant.core_contracts.errors import CausalityViolationError, InvalidProbabilityError
from evquant.core_contracts.numeric import as_open_probabilities, logarithmic_pool
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.timeutils import ensure_utc
from evquant.normalization_alignment.asof import filter_asof

BLEND_VERSION: Final = "logpool-blend/1"
UNRELIABLE_MODEL_FLAGS: Final = frozenset(
    {QualityFlag.MODEL_FALLBACK_PRIOR, QualityFlag.INSUFFICIENT_HISTORY}
)
_SECONDS_PER_HOUR: Final = 3600.0
_SECONDS_PER_DAY: Final = 86_400.0


@dataclass(frozen=True, slots=True)
class BlendConfig:
    max_model_weight: float = 0.5
    model_precision: float = 1.0
    market_precision: float = 1.0
    tau_scale_hours: float = 24.0
    market_sharpening: float = 3.0
    model_half_life_days: float = 7.0
    market_half_life_hours: float = 12.0
    oos_prior_matches: float = 200.0
    oos_min_matches: int = 50
    oos_skill_scale: float = 20.0
    oos_skill_cap: float = 2.0

    def __post_init__(self) -> None:
        if not (math.isfinite(self.max_model_weight) and 0.0 <= self.max_model_weight <= 1.0):
            raise ValueError(f"max_model_weight fora de [0, 1]: {self.max_model_weight}")
        positive = {
            "model_precision": self.model_precision,
            "market_precision": self.market_precision,
            "tau_scale_hours": self.tau_scale_hours,
            "model_half_life_days": self.model_half_life_days,
            "market_half_life_hours": self.market_half_life_hours,
            "oos_prior_matches": self.oos_prior_matches,
            "oos_skill_scale": self.oos_skill_scale,
            "oos_skill_cap": self.oos_skill_cap,
        }
        for name, value in positive.items():
            if not (math.isfinite(value) and value > 0.0):
                raise ValueError(f"{name} tem de ser finito e > 0, recebido {value}")
        if not (math.isfinite(self.market_sharpening) and self.market_sharpening >= 0.0):
            raise ValueError(f"market_sharpening tem de ser >= 0: {self.market_sharpening}")
        if self.oos_min_matches < 0:
            raise ValueError(f"oos_min_matches tem de ser >= 0: {self.oos_min_matches}")


# --------------------------------------------------------------------------- desempenho OOS


@dataclass(frozen=True, slots=True)
class OosObservation:
    """Previsão feita antes do kickoff e o resultado observado depois (índice canónico)."""

    match_id: str
    kickoff_utc: datetime
    predicted_at_utc: datetime
    result_effective_ts_utc: datetime
    p_model: tuple[float, ...]
    p_market: tuple[float, ...]
    outcome: int

    def __post_init__(self) -> None:
        kick = ensure_utc(self.kickoff_utc, field="kickoff_utc")
        if ensure_utc(self.predicted_at_utc, field="predicted_at_utc") >= kick:
            raise CausalityViolationError(f"{self.match_id}: previsão feita depois do kickoff")
        if ensure_utc(self.result_effective_ts_utc, field="result_effective_ts_utc") <= kick:
            raise CausalityViolationError(f"{self.match_id}: resultado conhecido antes do kickoff")
        model = as_open_probabilities(self.p_model, min_size=2)
        market = as_open_probabilities(self.p_market, min_size=2)
        if model.size != market.size:
            raise InvalidProbabilityError(f"{self.match_id}: tamanhos diferentes")
        for name, probs in (("p_model", model), ("p_market", market)):
            if abs(math.fsum(probs.tolist()) - 1.0) > 1e-9:
                raise InvalidProbabilityError(f"{self.match_id}: {name} não soma 1")
        if isinstance(self.outcome, bool) or not 0 <= self.outcome < model.size:
            raise ValueError(f"{self.match_id}: resultado {self.outcome!r} fora do mercado")


@dataclass(frozen=True, slots=True)
class OosPerformance:
    """Log-loss médio do modelo e do mercado nos mesmos jogos liquidados até ``t_decision``."""

    t_decision_utc: datetime
    n: int
    model_log_loss: float | None
    market_log_loss: float | None
    future_excluded: int

    @property
    def delta(self) -> float:
        """LL_mercado − LL_modelo (> 0: o modelo foi melhor); 0 sem observações."""
        if self.n == 0 or self.model_log_loss is None or self.market_log_loss is None:
            return 0.0
        return self.market_log_loss - self.model_log_loss


def oos_performance(
    observations: Sequence[OosObservation],
    *,
    t_decision_utc: datetime,
    window: timedelta | None = None,
) -> OosPerformance:
    """Desempenho as-of: só jogos com resultado conhecido em ``t_decision_utc`` (e, com
    ``window``, com kickoff em ``[t_decision − window, t_decision)``)."""
    t_dec = ensure_utc(t_decision_utc, field="t_decision_utc")
    if window is not None and window <= timedelta(0):
        raise ValueError(f"window tem de ser > 0, recebido {window}")
    known = filter_asof(
        observations, t_decision_utc=t_dec, effective_ts=lambda o: o.result_effective_ts_utc
    )
    rows = [o for o in known.records if window is None or o.kickoff_utc >= t_dec - window]
    ids = [o.match_id for o in rows]
    if len(set(ids)) != len(ids):
        raise ValueError("match_id repetido nas observações OOS")
    if not rows:
        return OosPerformance(t_dec, 0, None, None, known.future_excluded)
    model = math.fsum(-math.log(o.p_model[o.outcome]) for o in rows) / len(rows)
    market = math.fsum(-math.log(o.p_market[o.outcome]) for o in rows) / len(rows)
    return OosPerformance(t_dec, len(rows), model, market, known.future_excluded)


# --------------------------------------------------------------------------- peso


@dataclass(frozen=True, slots=True)
class BlendWeight:
    """Peso do modelo e as suas componentes (todas auditáveis no feed)."""

    weight: float
    raw_weight: float
    tau_hours: float
    tau_factor: float
    model_freshness: float
    market_freshness: float
    oos_skill: float
    oos_matches: int
    flags: tuple[QualityFlag, ...]


def _hours(later: datetime, earlier: datetime) -> float:
    return (later - earlier).total_seconds() / _SECONDS_PER_HOUR


def blend_weight(
    *,
    kickoff_utc: datetime,
    t_decision_utc: datetime,
    model_info_ts_utc: datetime,
    market_effective_ts_utc: datetime,
    oos: OosPerformance | None,
    model_flags: Sequence[QualityFlag] = (),
    config: BlendConfig | None = None,
) -> BlendWeight:
    """Peso do modelo. Causalidade: modelo, cotação e OOS conhecidos em ``t_decision`` e
    ``t_decision < kickoff`` (:class:`CausalityViolationError` caso contrário)."""
    cfg = config or BlendConfig()
    t_dec = ensure_utc(t_decision_utc, field="t_decision_utc")
    kick = ensure_utc(kickoff_utc, field="kickoff_utc")
    model_ts = ensure_utc(model_info_ts_utc, field="model_info_ts_utc")
    market_ts = ensure_utc(market_effective_ts_utc, field="market_effective_ts_utc")
    if t_dec >= kick:
        raise CausalityViolationError("t_decision_utc não é anterior ao kickoff")
    if model_ts > t_dec or market_ts > t_dec:
        raise CausalityViolationError("modelo ou cotação posteriores a t_decision_utc")
    if oos is not None and oos.t_decision_utc > t_dec:
        raise CausalityViolationError("desempenho OOS calculado com informação futura")

    tau = _hours(kick, t_dec)
    tau_factor = 1.0 + cfg.market_sharpening * math.exp(-tau / cfg.tau_scale_hours)
    model_age_days = (t_dec - model_ts).total_seconds() / _SECONDS_PER_DAY
    model_fresh = 0.5 ** (model_age_days / cfg.model_half_life_days)
    market_fresh = 0.5 ** (_hours(t_dec, market_ts) / cfg.market_half_life_hours)
    n = 0 if oos is None else oos.n
    flags: list[QualityFlag] = []
    if n < cfg.oos_min_matches or n == 0:
        flags.append(QualityFlag.OOS_INSUFFICIENT)
    delta = 0.0 if oos is None else oos.delta
    skill = (n / (n + cfg.oos_prior_matches)) * min(
        cfg.oos_skill_cap, math.exp(cfg.oos_skill_scale * delta)
    )
    reliable = UNRELIABLE_MODEL_FLAGS.isdisjoint(model_flags)
    pi_model = cfg.model_precision * skill * model_fresh if reliable else 0.0
    pi_market = cfg.market_precision * tau_factor * market_fresh
    raw = pi_model / (pi_model + pi_market) if pi_model + pi_market > 0.0 else 0.0
    weight = min(cfg.max_model_weight, raw)
    if weight == 0.0:
        flags.append(QualityFlag.BLEND_MARKET_ONLY)
    return BlendWeight(
        weight=weight,
        raw_weight=raw,
        tau_hours=tau,
        tau_factor=tau_factor,
        model_freshness=model_fresh,
        market_freshness=market_fresh,
        oos_skill=skill,
        oos_matches=n,
        flags=tuple(sorted(set(flags), key=lambda f: f.value)),
    )


# --------------------------------------------------------------------------- combinação


@dataclass(frozen=True, slots=True)
class BlendResult:
    """``p_model`` final (o que entra em ``p_used`` com ``p_source = model``) e auditoria."""

    p_model: tuple[float, ...]
    p_model_raw: tuple[float, ...]
    p_market_fair: tuple[float, ...]
    weight: BlendWeight
    flags: tuple[QualityFlag, ...]


def blend_probabilities(
    p_model_raw: Sequence[float],
    p_market_fair: Sequence[float],
    weight: BlendWeight,
    *,
    model_flags: Sequence[QualityFlag] = (),
) -> BlendResult:
    """Pool logarítmico com o peso dado; as flags juntam as do modelo e as do peso."""
    raw = tuple(float(p) for p in p_model_raw)
    fair = tuple(float(p) for p in p_market_fair)
    pooled = logarithmic_pool(raw, fair, weight.weight)
    flags = tuple(sorted({*model_flags, *weight.flags}, key=lambda f: f.value))
    return BlendResult(
        p_model=pooled,
        p_model_raw=raw,
        p_market_fair=fair,
        weight=weight,
        flags=flags,
    )
