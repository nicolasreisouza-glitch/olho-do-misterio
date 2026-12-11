"""Closing Line Value (CLV): em odd e sem margem (no-vig), incluindo linhas com push e quarto.

Definições (seleção i, odd executada o, odds de fecho da referência sharp c, de-vigging q):

* CLV em odd     = o / c_i − 1
* CLV no-vig     = o · q_i − 1, com q = devig(c) do MESMO mercado e da MESMA linha

Porque é que a mesma fórmula vale para linhas com push (AH/O/U inteiras) e de quarto
(x.25/x.75): seja A a fração esperada da stake que ganha e B a que perde (ver
:class:`evquant.risk_bankroll.settlement.OutcomeProbabilities`). O EV por unidade é
``A·(o − 1) − B``; a odd justa é ``o* = (A + B)/A``, logo ``q = 1/o* = A/(A + B)`` e

    EV(o) = A·o − (A + B) = (A + B)·(o·q − 1).

Ou seja, o CLV no-vig é o EV **por unidade de stake em risco** (não devolvida). A fração em
risco ``A + B`` exige um modelo de golos para P(push); sem ele, só se sabe que está em
``[1 − refundable_share, 1]``: 1 em linhas x.5 e no 1X2, ``[½, 1]`` em linhas de quarto e
``[0, 1]`` em linhas inteiras. :func:`expected_pnl_bounds` devolve esse intervalo em vez de
inventar P(push). A identidade é verificada por enumeração exaustiva de resultados nos testes.

Fail-closed: fecho de outra linha (ex.: apostou −0,25 e o fecho só existe em −0,5) levanta
:class:`SettlementError` — converter entre linhas exige um modelo de golos (Marco 2).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from evquant.core_contracts.errors import SettlementError
from evquant.core_contracts.schemas import (
    ClosingRecord,
    DecisionRecord,
    ExecutionRecord,
    MarketKey,
    MarketKind,
    check_closing,
)
from evquant.modeling_calibration.devig import DevigMethod, DevigResult, devig
from evquant.risk_bankroll.settlement import line_legs


@dataclass(frozen=True, slots=True, eq=False)
class ClvResult:
    clv_odds: float
    clv_no_vig: float
    p_close: float
    devig: DevigResult
    refundable_share: float

    @property
    def min_at_risk(self) -> float:
        return 1.0 - self.refundable_share


def closing_line_value(
    odds_exec: float,
    closing_odds: Sequence[float],
    selection: int,
    method: DevigMethod | None = None,
    *,
    refundable_share: float = 0.0,
) -> ClvResult:
    """CLV de uma seleção (paridade com ``clv`` de ``app/quant.js``)."""
    result = devig(list(closing_odds), method)
    size = int(result.probabilities.size)
    if isinstance(selection, bool) or not isinstance(selection, int) or not 0 <= selection < size:
        raise SettlementError(f"seleção {selection!r} fora de 0..{size - 1}")
    o = float(odds_exec)
    if not o > 1.0 or o == float("inf"):
        raise SettlementError(f"odd executada tem de ser finita e > 1.0, recebido {odds_exec!r}")
    if not 0.0 <= refundable_share <= 1.0:
        raise SettlementError(
            f"refundable_share tem de estar em [0, 1], recebido {refundable_share}"
        )
    p_close = float(result.probabilities[selection])
    return ClvResult(
        clv_odds=o / float(closing_odds[selection]) - 1.0,
        clv_no_vig=o * p_close - 1.0,
        p_close=p_close,
        devig=result,
        refundable_share=refundable_share,
    )


def refundable_share(market: MarketKey) -> float:
    """Fração máxima da stake que pode ser devolvida: 0 (1X2, x.5), ½ (quarto), 1 (inteira)."""
    if market.kind is MarketKind.ONE_X_TWO or market.line is None:
        return 0.0
    legs = line_legs(market.line)
    pushable = sum(1 for leg in legs if leg == round(leg))
    return pushable / len(legs)


def market_clv(
    market: MarketKey,
    selection: int,
    odds_exec: float,
    closing: ClosingRecord,
    method: DevigMethod | None = None,
) -> ClvResult:
    """CLV com o fecho do mesmo mercado e da mesma linha (senão :class:`SettlementError`)."""
    if closing.market != market:
        raise SettlementError(
            f"fecho em {closing.market.kind.value} {closing.market.line} ≠ aposta em "
            f"{market.kind.value} {market.line}: CLV entre linhas exige modelo de golos"
        )
    return closing_line_value(
        odds_exec,
        closing.closing_odds,
        selection,
        method,
        refundable_share=refundable_share(market),
    )


def execution_clv(
    decision: DecisionRecord,
    execution: ExecutionRecord,
    closing: ClosingRecord,
    method: DevigMethod | None = None,
) -> ClvResult:
    """CLV de uma execução, após verificar ``t_decision <= t_execution <= closing <= kickoff``."""
    check_closing(decision, execution, closing)
    return market_clv(decision.market, decision.outcome_index, execution.odds_exec, closing, method)


def expected_pnl_bounds(stake: float, clv: ClvResult) -> tuple[float, float]:
    """P&L esperado ao preço de fecho, ``stake·(A + B)·CLV no-vig`` com ``A + B`` desconhecido
    em ``[1 − refundable_share, 1]``: devolve ``(mínimo, máximo)``."""
    s = float(stake)
    if not 0.0 <= s < float("inf"):
        raise SettlementError(f"stake tem de ser finita e >= 0, recebido {stake!r}")
    ends = (s * clv.min_at_risk * clv.clv_no_vig, s * clv.clv_no_vig)
    return (min(ends), max(ends))
