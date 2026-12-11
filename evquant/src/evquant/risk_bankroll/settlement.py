"""Liquidação de apostas (1X2, Over/Under e Asian Handicap, incluindo linhas de quarto).

Convenções (as de :mod:`evquant.core_contracts.schemas`):

* AH: a linha é o handicap aplicado à equipa da casa; a seleção 1 (fora) joga com −linha.
* O/U: a linha é o total de golos; seleção 0 = over, 1 = under.
* Linhas de quarto (x.25 / x.75) dividem a stake em duas metades iguais nas linhas vizinhas
  ``linha − 0,25`` e ``linha + 0,25``. Ex.: AH −0,25 = ½ em 0 + ½ em −0,5;
  AH +0,25 = ½ em 0 + ½ em +0,5; O/U 2,25 = ½ em 2,0 + ½ em 2,5.

Cada metade (perna) ganha, anula (push) ou perde. Com golos inteiros e pernas a 0,5 de
distância, só há quatro combinações possíveis: (ganha, ganha) → ``WIN``,
(ganha, push) → ``HALF_WIN``, (push, perde) → ``HALF_LOSS``, (perde, perde) → ``LOSS``.
Linha inteira com margem ajustada 0 → ``VOID`` (stake devolvida).

P&L por resultado (stake s, odd o): WIN s·(o − 1); HALF_WIN s·(o − 1)/2; VOID 0;
HALF_LOSS −s/2; LOSS −s. É exatamente o ``settle`` de ``app/quant.js`` (paridade bit-a-bit).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum, StrEnum
from typing import Final

import numpy as np
from numpy.typing import ArrayLike, NDArray

from evquant.core_contracts.errors import SettlementError
from evquant.core_contracts.schemas import MarketKey, MarketKind

PMF_SUM_TOLERANCE: Final = 1e-9


class BetResult(StrEnum):
    """Resultado liquidado. Os valores são os de ``RESULTS`` em ``app/quant.js``."""

    WIN = "win"
    LOSS = "loss"
    VOID = "void"
    HALF_WIN = "half_win"
    HALF_LOSS = "half_loss"


BINARY_RESULTS: Final = frozenset({BetResult.WIN, BetResult.LOSS})
HALF_RESULTS: Final = frozenset({BetResult.HALF_WIN, BetResult.HALF_LOSS})


class _Leg(Enum):
    WIN = 1
    PUSH = 0
    LOSS = -1


_COMBINED: Final[dict[tuple[_Leg, ...], BetResult]] = {
    (_Leg.WIN,): BetResult.WIN,
    (_Leg.PUSH,): BetResult.VOID,
    (_Leg.LOSS,): BetResult.LOSS,
    (_Leg.WIN, _Leg.WIN): BetResult.WIN,
    (_Leg.PUSH, _Leg.WIN): BetResult.HALF_WIN,
    (_Leg.LOSS, _Leg.PUSH): BetResult.HALF_LOSS,
    (_Leg.LOSS, _Leg.LOSS): BetResult.LOSS,
}


def settle_pnl(stake: float, odds: float, result: BetResult) -> float:
    """P&L de uma aposta liquidada (mesma ordem de operações que ``settle`` no JS)."""
    s = _finite(stake, "stake")
    if s < 0.0:
        raise SettlementError(f"stake tem de ser >= 0, recebido {stake!r}")
    o = _finite(odds, "odds")
    if o <= 1.0:
        raise SettlementError(f"odds decimais têm de ser > 1.0, recebido {odds!r}")
    if result is BetResult.WIN:
        return s * (o - 1.0)
    if result is BetResult.LOSS:
        return -s
    if result is BetResult.HALF_WIN:
        return (s * (o - 1.0)) / 2.0
    if result is BetResult.HALF_LOSS:
        return -s / 2.0
    return 0.0


def binary_outcome(result: BetResult) -> int | None:
    """1/0 para calibração (Brier, log-loss, ECE); ``None`` para anuladas e meios resultados,
    que não são eventos binários e por isso ficam fora da calibração."""
    if result is BetResult.WIN:
        return 1
    if result is BetResult.LOSS:
        return 0
    return None


@dataclass(frozen=True, slots=True)
class CalibrationCounts:
    """Contagem mostrada na Revisão: "N binárias · X anuladas · Y meias"."""

    binary: int
    void: int
    half: int


def calibration_counts(results: tuple[BetResult, ...] | list[BetResult]) -> CalibrationCounts:
    return CalibrationCounts(
        binary=sum(1 for r in results if r in BINARY_RESULTS),
        void=sum(1 for r in results if r is BetResult.VOID),
        half=sum(1 for r in results if r in HALF_RESULTS),
    )


def line_legs(line: float) -> tuple[float, ...]:
    """Linhas das pernas: uma para x.0/x.5, duas (``linha ∓ 0,25``) para x.25/x.75."""
    value = _finite(line, "line")
    quarters = value * 4.0
    if abs(quarters - round(quarters)) > 1e-9:
        raise SettlementError(f"linha {line} não é múltiplo de 0,25")
    q = round(quarters)
    if q % 2 == 0:
        return (q / 4.0,)
    return ((q - 1) / 4.0, (q + 1) / 4.0)


def grade(market: MarketKey, selection: int, home_goals: int, away_goals: int) -> BetResult:
    """Resultado da seleção ``selection`` (índice em ``market.outcomes``) dado o resultado final."""
    _check_selection(market, selection)
    home = _goals(home_goals, "home_goals")
    away = _goals(away_goals, "away_goals")
    if market.kind is MarketKind.ONE_X_TWO:
        winner = 0 if home > away else (1 if home == away else 2)
        return BetResult.WIN if selection == winner else BetResult.LOSS
    line = market.line
    if line is None:  # garantido por MarketKey; mantido para o verificador de tipos
        raise SettlementError(f"{market.kind.value} exige linha")
    legs = tuple(
        _leg(_adjusted_margin(market.kind, selection, home, away, leg)) for leg in line_legs(line)
    )
    return _combine(legs)


@dataclass(frozen=True, slots=True)
class OutcomeProbabilities:
    """Probabilidades dos cinco resultados de uma seleção (somam 1).

    ``A = win + half_win/2`` é a fração esperada da stake que ganha e
    ``B = loss + half_loss/2`` a que perde; ``at_risk = A + B`` é a fração não devolvida.
    """

    win: float
    half_win: float
    void: float
    half_loss: float
    loss: float

    @property
    def winning_share(self) -> float:
        return self.win + self.half_win / 2.0

    @property
    def losing_share(self) -> float:
        return self.loss + self.half_loss / 2.0

    @property
    def at_risk(self) -> float:
        return self.winning_share + self.losing_share

    def expected_value(self, odds: float) -> float:
        """EV por unidade de stake: A·(o − 1) − B."""
        o = _finite(odds, "odds")
        if o <= 1.0:
            raise SettlementError(f"odds decimais têm de ser > 1.0, recebido {odds!r}")
        return self.winning_share * (o - 1.0) - self.losing_share

    def fair_odds(self) -> float:
        """Odd com EV nulo: 1 + B/A."""
        if self.winning_share <= 0.0:
            raise SettlementError("seleção sem probabilidade de ganhar: odd justa infinita")
        return 1.0 + self.losing_share / self.winning_share

    def no_vig_probability(self) -> float:
        """q = 1/odd justa = A/(A + B): é o que o de-vigging de um mercado justo devolve."""
        return self.winning_share / self.at_risk


def outcome_probabilities(
    score_pmf: ArrayLike, market: MarketKey, selection: int
) -> OutcomeProbabilities:
    """Probabilidades dos resultados a partir de uma matriz P(casa = i, fora = j).

    A matriz tem de ser 2-D, finita, não negativa e somar 1 ± 1e-9 (truncar e renormalizar é
    responsabilidade do modelo, nunca feito em silêncio aqui).
    """
    _check_selection(market, selection)
    pmf = _validated_pmf(score_pmf)
    totals = dict.fromkeys(BetResult, 0.0)
    rows, cols = pmf.shape
    for i in range(rows):
        for j in range(cols):
            mass = float(pmf[i, j])
            if mass > 0.0:
                totals[grade(market, selection, i, j)] += mass
    return OutcomeProbabilities(
        win=totals[BetResult.WIN],
        half_win=totals[BetResult.HALF_WIN],
        void=totals[BetResult.VOID],
        half_loss=totals[BetResult.HALF_LOSS],
        loss=totals[BetResult.LOSS],
    )


# --------------------------------------------------------------------------- internos


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        raise SettlementError(f"{name} tem de ser um real finito, recebido {value!r}")
    return float(value)


def _goals(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise SettlementError(f"{name} tem de ser um inteiro >= 0, recebido {value!r}")
    return value


def _check_selection(market: MarketKey, selection: int) -> None:
    size = len(market.outcomes)
    if isinstance(selection, bool) or not isinstance(selection, int) or not 0 <= selection < size:
        raise SettlementError(
            f"seleção {selection!r} fora de {market.kind.value} (0..{size - 1}: {market.outcomes})"
        )


def _adjusted_margin(kind: MarketKind, selection: int, home: int, away: int, leg: float) -> float:
    if kind is MarketKind.OVER_UNDER:
        total = home + away
        return total - leg if selection == 0 else leg - total
    diff = home - away
    return diff + leg if selection == 0 else -diff - leg


def _leg(margin: float) -> _Leg:
    if margin > 0.0:
        return _Leg.WIN
    if margin < 0.0:
        return _Leg.LOSS
    return _Leg.PUSH


def _combine(legs: tuple[_Leg, ...]) -> BetResult:
    key = tuple(sorted(legs, key=lambda leg: leg.value))
    result = _COMBINED.get(key)
    if result is None:
        raise SettlementError(f"combinação de pernas impossível numa linha de quarto: {legs}")
    return result


def _validated_pmf(score_pmf: ArrayLike) -> NDArray[np.float64]:
    try:
        pmf = np.array(score_pmf, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise SettlementError(f"matriz de resultados não numérica: {exc}") from None
    if pmf.ndim != 2 or pmf.shape[0] == 0 or pmf.shape[1] == 0:
        raise SettlementError(f"matriz de resultados tem de ser 2-D não vazia, forma {pmf.shape}")
    if not bool(np.all(np.isfinite(pmf))) or bool(np.any(pmf < 0.0)):
        raise SettlementError("matriz de resultados com valores negativos, NaN ou Inf")
    total = math.fsum(pmf.ravel().tolist())
    if abs(total - 1.0) > PMF_SUM_TOLERANCE:
        raise SettlementError(
            f"matriz de resultados soma {total!r}, fora de 1 ± {PMF_SUM_TOLERANCE}"
        )
    return pmf
