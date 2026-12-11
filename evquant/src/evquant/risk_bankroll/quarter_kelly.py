"""Kelly sobre a distribuição de liquidação (linhas asiáticas de quarto), em paridade com o JS.

Uma seleção liquida em cinco resultados, com retorno por unidade apostada (``b = o − 1``)::

    ganha +b   meio ganho +b/2   anulada 0   meio perdida −1/2   perdida −1

``G(f) = Σ π_k·log(1 + f·r_k)`` é estritamente côncava e ``f*`` resolve
``G'(f) = Σ π_k·r_k/(1 + f·r_k) = 0``:

* ``G'(0) = Σ π_k·r_k`` (EV da distribuição); se ``<= 0`` não há edge e ``f* = 0``;
* domínio ``1 + f·r_k > 0``: com ``π_perdida > 0`` a raiz está em ``(0, 1)`` (``G' → −∞`` em
  ``f → 1⁻``); só com meias perdas (perda máxima 1/2) ``f*`` pode bater no teto ``f = 1``;
* sem resultados perdedores e com EV > 0 o Kelly é ilimitado (arbitragem): recusado com erro.

A raiz é encontrada por bisseção com :data:`BISECTION_STEPS` passos fixos em ``[0, 1]``, só com
operações racionais (``+ − × ÷``) feitas pela mesma ordem que em ``kellyDistribution`` do JS:
resultado igual bit a bit nas duas linguagens (``Object.is`` em ``app/quant.test.mjs``).
Devolve-se o extremo esquerdo (``G' > 0``), o lado conservador.

Distribuição usada: a do Dixon-Coles para a seleção (:func:`selection_distribution`),
**inclinada** para a probabilidade usada no EV (``p_used``, que pode vir do blend com o
mercado): os resultados do lado ganhador (ganha, meio ganho) são multiplicados por
``c = p·L/((1 − p)·W)`` e tudo é renormalizado, com ``W = ganha + meio/2`` e
``L = perdida + meia/2``. Assim a probabilidade sem push ``W/(W + L)`` passa a ser
exatamente ``p`` e a forma (quanto é meio ganho/meia perda/push) vem do modelo. O EV que decide
o valor continua a ser ``p·o − 1`` (o do feed); só o tamanho muda.

Sem distribuição (jogo sem modelo), mantém-se o Kelly binário com ``KELLY_BINARY_APPROX``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from evquant.core_contracts.errors import InvalidRiskConfigError
from evquant.core_contracts.numeric import as_decimal_odds, as_open_probabilities
from evquant.core_contracts.schemas import MarketKey
from evquant.modeling_calibration.dixon_coles import ScoreMatrix, market_probabilities
from evquant.risk_bankroll.kelly import BetCandidate, KellyConfig
from evquant.risk_bankroll.sequential import OpenPosition, SequentialDecision, apply_risk_limits

BISECTION_STEPS: Final = 100
DISTRIBUTION_SUM_TOLERANCE: Final = 1e-9


@dataclass(frozen=True, slots=True)
class SettlementDistribution:
    """Probabilidades dos cinco resultados de liquidação de uma seleção (somam 1)."""

    win: float
    half_win: float
    void: float
    half_loss: float
    loss: float

    def __post_init__(self) -> None:
        values = self.as_tuple()
        for value in values:
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
                or value < 0.0
            ):
                raise InvalidRiskConfigError(f"probabilidade de liquidação inválida: {value!r}")
        total = math.fsum(values)
        if abs(total - 1.0) > DISTRIBUTION_SUM_TOLERANCE:
            raise InvalidRiskConfigError(f"distribuição de liquidação soma {total!r}, não 1")

    def as_tuple(self) -> tuple[float, float, float, float, float]:
        return (self.win, self.half_win, self.void, self.half_loss, self.loss)

    @property
    def winning_share(self) -> float:
        return self.win + self.half_win / 2.0

    @property
    def losing_share(self) -> float:
        return self.loss + self.half_loss / 2.0

    @property
    def no_push_probability(self) -> float:
        """``W/(W + L)``: a probabilidade binária equivalente (a ``p`` do feed)."""
        return self.winning_share / (self.winning_share + self.losing_share)


def selection_distribution(
    matrix: ScoreMatrix, market: MarketKey, outcome_index: int
) -> SettlementDistribution:
    """Distribuição de liquidação de uma seleção a partir da grelha Dixon-Coles."""
    selections = market_probabilities(matrix, market).selections
    if not 0 <= outcome_index < len(selections):
        raise InvalidRiskConfigError(f"resultado {outcome_index} fora do mercado {market.kind}")
    s = selections[outcome_index]
    return SettlementDistribution(s.win, s.half_win, s.void, s.half_loss, s.loss)


def tilt_distribution(dist: SettlementDistribution, p_target: float) -> SettlementDistribution:
    """Inclina ``dist`` para que ``W/(W + L) = p_target`` (``tiltDistribution`` no JS)."""
    as_open_probabilities(p_target)
    p = float(p_target)
    win_share = dist.win + dist.half_win / 2.0
    loss_share = dist.loss + dist.half_loss / 2.0
    if win_share <= 0.0 or loss_share <= 0.0:
        raise InvalidRiskConfigError("distribuição sem lado ganhador ou perdedor: não inclinável")
    c = p * loss_share / ((1.0 - p) * win_share)
    win = c * dist.win
    half_win = c * dist.half_win
    z = win + half_win + dist.void + dist.half_loss + dist.loss
    return SettlementDistribution(
        win / z, half_win / z, dist.void / z, dist.half_loss / z, dist.loss / z
    )


def _returns(odds: float) -> tuple[float, float, float, float, float]:
    b = odds - 1.0
    return (b, b / 2.0, 0.0, -0.5, -1.0)


def log_growth_slope(dist: SettlementDistribution, odds: float, f: float) -> float:
    """``G'(f) = Σ π·r/(1 + f·r)``, soma sequencial que salta resultados com ``π = 0``."""
    total = 0.0
    for p, r in zip(dist.as_tuple(), _returns(odds), strict=True):
        if p > 0.0:
            total += p * r / (1.0 + f * r)
    return total


def log_growth(dist: SettlementDistribution, odds: float, f: float) -> float:
    """``G(f) = Σ π·log(1 + f·r)`` (para verificação; não entra na paridade)."""
    return math.fsum(
        p * math.log1p(f * r) for p, r in zip(dist.as_tuple(), _returns(odds), strict=True) if p > 0
    )


def kelly_distribution(dist: SettlementDistribution, odds: float) -> float:
    """Fração de Kelly completa ``f*`` que maximiza ``E[log]`` (``kellyDistribution`` no JS)."""
    as_decimal_odds(odds)
    o = float(odds)
    if log_growth_slope(dist, o, 0.0) <= 0.0:
        return 0.0
    if dist.loss <= 0.0 and dist.half_loss <= 0.0:
        raise InvalidRiskConfigError("sem resultados perdedores e EV > 0: Kelly ilimitado")
    if dist.loss <= 0.0 and log_growth_slope(dist, o, 1.0) >= 0.0:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(BISECTION_STEPS):
        mid = (lo + hi) / 2.0
        if log_growth_slope(dist, o, mid) > 0.0:
            lo = mid
        else:
            hi = mid
    return lo


def size_new_bet_distribution(
    candidate: BetCandidate,
    distribution: SettlementDistribution,
    open_positions: Sequence[OpenPosition],
    config: KellyConfig,
) -> SequentialDecision:
    """Como :func:`~evquant.risk_bankroll.sequential.size_new_bet`, mas com ``f*`` a maximizar
    ``E[log]`` sobre ``distribution`` inclinada para ``candidate.p_model`` (``sizeNewBetDist``)."""
    p = float(candidate.p_model)
    o = float(candidate.odds_exec)
    ev = p * o - 1.0
    kelly = kelly_distribution(tilt_distribution(distribution, p), o)
    return apply_risk_limits(ev, kelly, candidate, open_positions, config)
