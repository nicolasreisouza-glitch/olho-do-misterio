"""Múltiplas (duplas a quíntuplas) numa única casa e exposição em vários jogos — paridade bit a
bit com ``multipleOf``, ``sizeMultiple`` e ``projectPositions`` de ``app/quant.js``.

Modelo (Entrega 3, decisões fechadas com o utilizador):

* **Uma casa**: todas as pernas cotadas na mesma casa, para caberem num só boletim.
* **Independência**: pernas de jogos diferentes e sem equipas repetidas (uma equipa que joga
  duas vezes no período tem resultados correlacionados pela forma/rotação). Sem linhas de quarto
  (meio ganho/meia perda numa múltipla fica para outra versão).
* ``P = ∏ p_i`` e ``Odd = ∏ odd_i`` (produtos sequenciais pela ordem das pernas);
  ``EV = P·Odd − 1``; Kelly binário ``f* = max(0, P − (1 − P)/(Odd − 1))``.
* Tamanho conservador: ``α = 0.10`` e teto de ``1 %`` da banca por múltipla
  (:class:`MultipleConfig`); a correlação ``ρ`` e os tetos de **evento** (3 %) e de **jornada**
  (10 %) são os da :class:`~evquant.risk_bankroll.kelly.KellyConfig` e aplicam-se a **cada**
  jogo e a **cada** jornada em que a múltipla tem pernas:

  1. ``c = min`` sobre as pernas de ``min(1/(1 + n_e·ρ_evento), 1/(1 + n_r·ρ_jornada))``, com
     ``n_e``/``n_r`` = posições abertas que tocam esse jogo/jornada;
  2. ``stake = min(α·f*·c, teto da múltipla)``;
  3. ``stake = min(stake, min_e max(0, teto evento − exposição aberta no jogo e))``;
  4. ``stake = min(stake, min_r max(0, teto jornada − exposição aberta na jornada r))``.

Uma posição aberta (:class:`Position`) pode estar em vários jogos/jornadas (uma múltipla
registada). Para dimensionar uma aposta **simples** com o pipeline sequencial existente,
:func:`project_positions` converte as posições em
:class:`~evquant.risk_bankroll.sequential.OpenPosition`: uma múltipla que toca o jogo/jornada da
aposta nova conta como estando nesse jogo/jornada (com a stake inteira); as outras ficam com uma
chave que não coincide. As somas ficam iguais às de uma lista só de simples.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Final

from evquant.core_contracts.errors import InvalidPortfolioError, InvalidRiskConfigError
from evquant.core_contracts.numeric import as_decimal_odds, as_open_probabilities
from evquant.core_contracts.schemas import is_quarter_line
from evquant.risk_bankroll.kelly import KellyConfig, StakeAdjustment
from evquant.risk_bankroll.sequential import OpenPosition

MIN_LEGS: Final = 2
MAX_LEGS: Final = 5


@dataclass(frozen=True, slots=True)
class MultipleConfig:
    """Fração de Kelly e teto por múltipla (frações da banca: 0.01 = 1 %)."""

    alpha: float = 0.10
    max_stake_pct: float = 0.01

    def __post_init__(self) -> None:
        for name, value in (("alpha", self.alpha), ("max_stake_pct", self.max_stake_pct)):
            if (
                isinstance(value, bool)
                or not isinstance(value, int | float)
                or not math.isfinite(value)
            ):
                raise InvalidRiskConfigError(
                    f"{name} tem de ser um real finito, recebido {value!r}"
                )
        if not 0.0 < self.alpha <= 1.0:
            raise InvalidRiskConfigError(f"alpha da múltipla em (0, 1], recebido {self.alpha}")
        if not 0.0 < self.max_stake_pct <= 1.0:
            raise InvalidRiskConfigError(
                f"teto da múltipla em (0, 1], recebido {self.max_stake_pct}"
            )


@dataclass(frozen=True, slots=True)
class Position:
    """Aposta aberta (simples ou múltipla) com os jogos e jornadas em que tem exposição."""

    event_ids: tuple[str, ...]
    round_ids: tuple[str, ...]
    stake_pct: float
    direction_key: str | None = None

    def __post_init__(self) -> None:
        for name, values in (("event_ids", self.event_ids), ("round_ids", self.round_ids)):
            if not values or any(not isinstance(v, str) or not v for v in values):
                raise InvalidPortfolioError(
                    f"{name} tem de ter strs não vazias, recebido {values!r}"
                )
        OpenPosition(self.event_ids[0], self.round_ids[0], self.stake_pct, self.direction_key)


@dataclass(frozen=True, slots=True)
class Leg:
    """Perna de uma múltipla: seleção de um jogo cotada numa casa."""

    match_id: str
    event_id: str
    round_id: str
    teams: tuple[str, str]
    book: str
    line: float | None
    p: float
    odds: float

    def __post_init__(self) -> None:
        for name, value in (
            ("match_id", self.match_id),
            ("event_id", self.event_id),
            ("round_id", self.round_id),
            ("book", self.book),
            *(("equipa", t) for t in self.teams),
        ):
            if not isinstance(value, str) or not value:
                raise InvalidPortfolioError(f"{name} tem de ser str não vazia, recebido {value!r}")
        as_open_probabilities(self.p)
        as_decimal_odds(self.odds)


@dataclass(frozen=True, slots=True)
class Multiple:
    """Produto das pernas: probabilidade combinada, odd total e EV."""

    legs: tuple[Leg, ...]
    book: str
    p: float
    odds: float
    expected_value: float
    kelly_full: float


@dataclass(frozen=True, slots=True)
class MultipleDecision:
    """Stake de uma múltipla (fração da banca). ``adjustments`` pela ordem de aplicação."""

    multiple: Multiple
    kelly_fractional: float
    correlation_factor: float
    stake_pct: float
    adjustments: tuple[StakeAdjustment, ...]


def multiple_problem(legs: Sequence[Leg]) -> str | None:
    """Motivo (PT) para as pernas não formarem uma múltipla válida, ou ``None``."""
    if not MIN_LEGS <= len(legs) <= MAX_LEGS:
        return f"uma múltipla tem de {MIN_LEGS} a {MAX_LEGS} pernas"
    books = {leg.book for leg in legs}
    if len(books) != 1:
        return "todas as pernas têm de ser da mesma casa (um só boletim)"
    matches = [leg.match_id for leg in legs]
    if len(set(matches)) != len(matches):
        return "duas pernas do mesmo jogo não são independentes"
    teams = [team for leg in legs for team in leg.teams]
    if len(set(teams)) != len(teams):
        return "a mesma equipa em duas pernas não é independente"
    if any(is_quarter_line(leg.line) for leg in legs):
        return "linhas de quarto (x,25/x,75) ainda não entram em múltiplas"
    return None


def multiple_of(legs: Sequence[Leg]) -> Multiple:
    """Combina as pernas (falha com ``InvalidPortfolioError`` se não forem independentes)."""
    problem = multiple_problem(legs)
    if problem is not None:
        raise InvalidPortfolioError(problem)
    p = 1.0
    odds = 1.0
    for leg in legs:
        p *= leg.p
        odds *= leg.odds
    if not 0.0 < p < 1.0:
        raise InvalidPortfolioError(f"probabilidade combinada fora de (0, 1): {p!r}")
    ev = p * odds - 1.0
    raw = p - (1.0 - p) / (odds - 1.0)
    return Multiple(
        legs=tuple(legs),
        book=legs[0].book,
        p=p,
        odds=odds,
        expected_value=ev,
        kelly_full=raw if raw > 0.0 else 0.0,
    )


def size_multiple(
    multiple: Multiple,
    positions: Sequence[Position],
    config: KellyConfig,
    multiple_config: MultipleConfig,
) -> MultipleDecision:
    """Stake da múltipla face às posições abertas (simples e múltiplas)."""
    if multiple_config.max_stake_pct > config.max_event_pct:
        raise InvalidRiskConfigError("o teto da múltipla não pode exceder o teto por evento")
    fractional = multiple_config.alpha * multiple.kelly_full
    if fractional <= 0.0:
        return MultipleDecision(multiple, 0.0, 1.0, 0.0, (StakeAdjustment.NO_EDGE,))
    events = _unique([leg.event_id for leg in multiple.legs])
    rounds = _unique([leg.round_id for leg in multiple.legs])
    corr = 1.0
    for event in events:
        n = len([x for x in positions if event in x.event_ids])
        corr = min(corr, 1.0 / (1.0 + n * config.rho_event))
    for round_id in rounds:
        n = len([x for x in positions if round_id in x.round_ids])
        corr = min(corr, 1.0 / (1.0 + n * config.rho_round))
    adjustments: list[StakeAdjustment] = []
    if corr < 1.0:
        adjustments.append(StakeAdjustment.CORRELATION_REDUCED)
    stake = fractional * corr
    if stake > multiple_config.max_stake_pct:
        stake = multiple_config.max_stake_pct
        adjustments.append(StakeAdjustment.CAPPED_BET)
    room_event = _room(events, positions, config.max_event_pct, by_event=True)
    if stake > room_event:
        stake = room_event
        adjustments.append(StakeAdjustment.CAPPED_EVENT)
    room_round = _room(rounds, positions, config.max_round_pct, by_event=False)
    if stake > room_round:
        stake = room_round
        adjustments.append(StakeAdjustment.CAPPED_ROUND)
    return MultipleDecision(multiple, fractional, corr, stake, tuple(adjustments))


def project_positions(
    positions: Sequence[Position], event_id: str, round_id: str
) -> tuple[OpenPosition, ...]:
    """Posições vistas por uma aposta simples em ``(event_id, round_id)`` (ver módulo)."""
    out: list[OpenPosition] = []
    for x in positions:
        event = event_id if event_id in x.event_ids else x.event_ids[0]
        round_ = round_id if round_id in x.round_ids else x.round_ids[0]
        out.append(OpenPosition(event, round_, x.stake_pct, x.direction_key))
    return tuple(out)


LEG_RESULTS: Final = ("win", "loss", "void")


def settle_multiple(stake: float, leg_odds: Sequence[float], results: Sequence[str]) -> float:
    """P&L de uma múltipla: perde tudo se alguma perna perder; pernas anuladas saem do produto
    (odd 1); só ``win``/``loss``/``void`` (sem linhas de quarto) — ``settleMultiple`` no JS."""
    if len(leg_odds) != len(results) or not leg_odds:
        raise InvalidPortfolioError("uma odd e um resultado por perna")
    for result in results:
        if result not in LEG_RESULTS:
            raise InvalidPortfolioError(f"resultado de perna inválido: {result!r}")
    if "loss" in results:
        return -stake
    odds = 1.0
    for o, result in zip(leg_odds, results, strict=True):
        if result == "win":
            as_decimal_odds(o)
            odds *= float(o)
    return stake * (odds - 1.0)


def expected_log_growth(p: float, odds: float, stake_pct: float) -> float:
    """``E[log] = p·log(1 + s·(o − 1)) + (1 − p)·log(1 − s)`` de uma aposta binária."""
    return p * math.log1p(stake_pct * (odds - 1.0)) + (1.0 - p) * math.log1p(-stake_pct)


# --------------------------------------------------------------------------- internos


def _unique(values: Sequence[str]) -> list[str]:
    seen: list[str] = []
    for v in values:
        if v not in seen:
            seen.append(v)
    return seen


def _room(
    keys: Sequence[str], positions: Sequence[Position], cap: float, *, by_event: bool
) -> float:
    room = cap
    for key in keys:
        used = 0.0
        for x in positions:
            if key in (x.event_ids if by_event else x.round_ids):
                used += x.stake_pct
        free = cap - used
        free = free if free > 0.0 else 0.0
        room = min(room, free)
    return room
