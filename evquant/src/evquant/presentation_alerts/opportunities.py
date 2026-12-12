"""«Oportunidades do Dia»: cartões simples e múltiplas automáticas a partir de um ``MesaFeed`` —
paridade com ``recommend``/``autoMultiples`` de ``app/quant.js``.

Cada cartão responde a: em que jogo, que aposta (em português), em que casa e a que odd, com que
**probabilidade estimada** (a ``p_used`` do feed: quase sempre a Pinnacle sem margem, porque o
modelo ainda perde para o mercado fora da amostra), quanto colocar e com que confiança.

Regras (decisões da Entrega 3):

* **As minhas casas**: só se recomenda entre as casas escolhidas pelo utilizador (vazio = todas
  as casas do feed). Se nenhuma das escolhidas tiver o EV mínimo mas outra casa do feed tiver,
  o cartão fica em modo **odd mínima** (``mode = "min_odds"``): mostra ``(1 + EV mín.)/p`` para o
  utilizador comparar com a sua casa (as casas licenciadas em Portugal não estão na The Odds
  API) e a melhor odd do feed só como referência.
* Stake pelo pipeline sequencial existente (Kelly binário, ou E[log] sobre a distribuição nas
  linhas de quarto com modelo), face às posições abertas — incluindo múltiplas registadas, via
  :func:`~evquant.risk_bankroll.multiples.project_positions`.
* **Selo de confiança** (determinístico, a partir das flags):

  - *baixa*: odds desatualizadas (``stale``/``provider_stale``), relógio da fonte adiantado
    (``clock_skew``), margem da referência por recurso (``devig_fallback_multiplicative``,
    ``devig_solver_failed``, ``non_positive_margin``) ou sinal Steam/RLM a favor de outro
    resultado do mesmo mercado;
  - *média*: sem contexto ou contexto incompleto, modelo de recurso/histórico curto, ou
    probabilidade só do mercado (``blend_market_only``);
  - *alta*: nenhuma das anteriores.

* Ordem: primeiro os cartões com casa, por crescimento esperado da banca ``E[log]`` com a stake
  sugerida (decrescente); depois os de odd mínima, por EV da referência.

Múltiplas automáticas: por casa, a melhor seleção +EV de cada jogo nessa casa (sem linhas de
quarto), as :data:`AUTO_POOL` melhores por EV, todas as duplas e triplas independentes
(:mod:`evquant.risk_bankroll.multiples`) com EV combinado >= EV mínimo e stake > 0, ordenadas por
``E[log]``; ficam as :data:`AUTO_KEEP` melhores de cada tamanho. Cada sugestão é dimensionada
face às posições abertas, não às outras sugestões (registar uma muda as restantes).
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Final, Literal

from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import (
    FeedMarket,
    FeedMatch,
    FeedQuote,
    MarketKind,
    MesaFeed,
    is_quarter_line,
)
from evquant.modeling_calibration.dixon_coles import score_matrix
from evquant.risk_bankroll.kelly import BetCandidate, KellyConfig
from evquant.risk_bankroll.multiples import (
    Leg,
    MultipleConfig,
    MultipleDecision,
    Position,
    expected_log_growth,
    multiple_of,
    multiple_problem,
    project_positions,
    size_multiple,
)
from evquant.risk_bankroll.quarter_kelly import (
    log_growth,
    selection_distribution,
    size_new_bet_distribution,
    tilt_distribution,
)
from evquant.risk_bankroll.sequential import (
    final_stake,
    min_value_odds,
    size_new_bet,
    validate_min_ev,
)

AUTO_POOL: Final = 12
AUTO_KEEP: Final = 10
AUTO_SIZES: Final = (2, 3)
MINUS: Final = "−"

Confidence = Literal["alta", "media", "baixa"]
EventKey = Callable[[FeedMatch], tuple[str, str]]
"""``(event_id, round_id)`` de um jogo, as mesmas chaves das apostas registadas."""

_LOW: Final[tuple[tuple[frozenset[QualityFlag], str], ...]] = (
    (
        frozenset({QualityFlag.STALE, QualityFlag.PROVIDER_STALE}),
        "Odds possivelmente desatualizadas",
    ),
    (frozenset({QualityFlag.CLOCK_SKEW}), "Relógio da fonte adiantado"),
    (
        frozenset(
            {
                QualityFlag.DEVIG_FALLBACK_MULTIPLICATIVE,
                QualityFlag.DEVIG_SOLVER_FAILED,
                QualityFlag.NON_POSITIVE_MARGIN,
            }
        ),
        "Margem da referência calculada por recurso",
    ),
)
SIGNAL_AGAINST: Final = "Mercado afiado a mexer contra esta aposta"
NO_CONTEXT: Final = "Sem dados de contexto (onzes, lesões, fadiga)"
_MEDIUM: Final[tuple[tuple[frozenset[QualityFlag], str], ...]] = (
    (
        frozenset(
            {
                QualityFlag.LINEUP_UNCONFIRMED,
                QualityFlag.PLAYER_DATA_MISSING,
                QualityFlag.CONTEXT_WINDOW_INCOMPLETE,
                QualityFlag.TRAVEL_UNKNOWN,
            }
        ),
        "Contexto incompleto",
    ),
    (
        frozenset(
            {
                QualityFlag.MODEL_MISSING,
                QualityFlag.MODEL_FALLBACK_PREVIOUS,
                QualityFlag.MODEL_FALLBACK_PRIOR,
                QualityFlag.MODEL_NOT_CONVERGED,
                QualityFlag.INSUFFICIENT_HISTORY,
            }
        ),
        "Modelo de recurso ou histórico curto",
    ),
    (frozenset({QualityFlag.BLEND_MARKET_ONLY}), "Probabilidade só do mercado (modelo sem peso)"),
)


@dataclass(frozen=True, slots=True)
class Preferences:
    """Escolhas do utilizador: casas onde aposta (vazio = todas), EV mínimo e risco."""

    books: tuple[str, ...] = ()
    min_ev: float = 0.02
    config: KellyConfig = field(default_factory=KellyConfig)
    multiple_config: MultipleConfig = field(default_factory=MultipleConfig)

    def __post_init__(self) -> None:
        validate_min_ev(self.min_ev)


@dataclass(frozen=True, slots=True)
class Recommendation:
    """Um cartão. Em ``mode = "min_odds"`` não há casa/odd/EV/stake (ficam ``None``/0)."""

    match_id: str
    competition: str
    home: str
    away: str
    kickoff_utc: datetime
    event_id: str
    round_id: str
    market: MarketKind
    line: float | None
    outcome_index: int
    outcome: str
    selection: str
    market_label: str
    mode: Literal["book", "min_odds"]
    book: str | None
    odds: float | None
    p_used: float
    p_implied: float | None
    edge: float | None
    expected_value: float | None
    min_odds: float
    stake_pct: float
    kelly_mode: Literal["binary", "distribution"]
    adjustments: tuple[str, ...]
    growth: float
    confidence: Confidence
    reasons: tuple[str, ...]
    ref_book: str
    ref_odds: float
    ref_expected_value: float


@dataclass(frozen=True, slots=True)
class MultipleSuggestion:
    decision: MultipleDecision
    growth: float
    selections: tuple[str, ...]


def format_line(value: float) -> str:
    """Número de linha em PT (vírgula decimal, sem sinal): 2.5 → «2,5», 1.0 → «1»."""
    x = abs(value)
    text = str(int(x)) if x.is_integer() else repr(x)
    return text.replace(".", ",")


def signed_line(value: float) -> str:
    """Handicap com sinal: −0.25 → «−0,25», 0.5 → «+0,5», 0 → «0»."""
    if value == 0.0:
        return "0"
    return ("+" if value > 0.0 else MINUS) + format_line(value)


def selection_label(match: FeedMatch, market: FeedMarket, index: int) -> str:
    """A aposta em português: «Benfica vence», «Mais de 2,5 golos», «Porto −0,25 (AH)»."""
    if market.market is MarketKind.ONE_X_TWO:
        return (f"{match.home} vence", "Empate", f"{match.away} vence")[index]
    line = 0.0 if market.line is None else market.line
    if market.market is MarketKind.OVER_UNDER:
        return f"{('Mais', 'Menos')[index]} de {format_line(line)} golos"
    team, handicap = (match.home, line) if index == 0 else (match.away, -line)
    return f"{team} {signed_line(handicap)} (AH)"


def market_label(market: FeedMarket) -> str:
    if market.market is MarketKind.ONE_X_TWO:
        return "Resultado final (1X2)"
    line = 0.0 if market.line is None else market.line
    if market.market is MarketKind.OVER_UNDER:
        return f"Total de golos {format_line(line)}"
    return f"Handicap asiático {signed_line(line)}"


def confidence_of(
    match: FeedMatch, market: FeedMarket, index: int, quote: FeedQuote
) -> tuple[Confidence, tuple[str, ...]]:
    """Selo e motivos (PT) para a seleção ``index`` cotada em ``quote``."""
    flags: set[QualityFlag] = {*market.flags, *quote.flags, *market.sharp.flags}
    if match.model is not None:
        flags.update(match.model.flags)
    if match.context is not None:
        flags.update(match.context.flags)
    if market.moves is not None:
        flags.update(market.moves.flags)
    low = [text for group, text in _LOW if flags & group]
    signals = market.moves.signals if market.moves is not None else ()
    if any(s.outcome != market.outcomes[index] for s in signals):
        low.append(SIGNAL_AGAINST)
    medium = [] if match.context is not None else [NO_CONTEXT]
    medium.extend(text for group, text in _MEDIUM if flags & group)
    level: Confidence = "baixa" if low else "media" if medium else "alta"
    return level, (*low, *medium)


def recommend(
    feed: MesaFeed,
    preferences: Preferences,
    positions: Sequence[Position],
    event_key: EventKey,
) -> tuple[Recommendation, ...]:
    """Cartões do dia, já ordenados (ver módulo)."""
    min_ev = preferences.min_ev
    mine = set(preferences.books)
    with_book: list[Recommendation] = []
    min_odds_cards: list[Recommendation] = []
    for match in feed.matches:
        event_id, round_id = event_key(match)
        open_here = project_positions(positions, event_id, round_id)
        for market in match.markets:
            distribution_mode = (
                match.model is not None
                and is_quarter_line(market.line)
                and QualityFlag.KELLY_BINARY_APPROX not in market.flags
            )
            for index, outcome in enumerate(market.outcomes):
                best_all = _best(market.targets, index)
                if best_all is None:
                    continue
                p = market.p_used[index]
                ref_odds = best_all.odds[index]
                ref_ev = p * ref_odds - 1.0
                candidates = [t for t in market.targets if not mine or t.book in mine]
                best_mine = _best(candidates, index)
                use_book = best_mine is not None and p * best_mine.odds[index] - 1.0 >= min_ev
                if not use_book and ref_ev < min_ev:
                    continue
                quote = best_mine if use_book and best_mine is not None else best_all
                level, reasons = confidence_of(match, market, index, quote)
                base = Recommendation(
                    match_id=match.match_id,
                    competition=match.competition,
                    home=match.home,
                    away=match.away,
                    kickoff_utc=match.kickoff_utc,
                    event_id=event_id,
                    round_id=round_id,
                    market=market.market,
                    line=market.line,
                    outcome_index=index,
                    outcome=outcome,
                    selection=selection_label(match, market, index),
                    market_label=market_label(market),
                    mode="min_odds",
                    book=None,
                    odds=None,
                    p_used=p,
                    p_implied=None,
                    edge=None,
                    expected_value=None,
                    min_odds=min_value_odds(p, min_ev),
                    stake_pct=0.0,
                    kelly_mode="distribution" if distribution_mode else "binary",
                    adjustments=(),
                    growth=0.0,
                    confidence=level,
                    reasons=reasons,
                    ref_book=best_all.book,
                    ref_odds=ref_odds,
                    ref_expected_value=ref_ev,
                )
                if not use_book or best_mine is None:
                    min_odds_cards.append(base)
                    continue
                odds = best_mine.odds[index]
                candidate = BetCandidate("novo", event_id, round_id, p, odds, None)
                if distribution_mode and match.model is not None:
                    grid = score_matrix(
                        match.model.lambda_home,
                        match.model.lambda_away,
                        match.model.rho,
                        max_goals=match.model.max_goals,
                    )
                    dist = selection_distribution(grid, market.key, index)
                    decision = size_new_bet_distribution(
                        candidate, dist, open_here, preferences.config
                    )
                    stake = final_stake(decision, min_ev)
                    growth = log_growth(tilt_distribution(dist, p), odds, stake)
                else:
                    decision = size_new_bet(candidate, open_here, preferences.config)
                    stake = final_stake(decision, min_ev)
                    growth = expected_log_growth(p, odds, stake)
                implied = 1.0 / odds
                with_book.append(
                    replace(
                        base,
                        mode="book",
                        book=best_mine.book,
                        odds=odds,
                        p_implied=implied,
                        edge=p - implied,
                        expected_value=decision.expected_value,
                        stake_pct=stake,
                        adjustments=tuple(a.value for a in decision.adjustments),
                        growth=growth,
                    )
                )
    with_book.sort(key=lambda r: (-r.growth, *_order(r)))
    min_odds_cards.sort(key=lambda r: (-r.ref_expected_value, *_order(r)))
    return (*with_book, *min_odds_cards)


def auto_multiples(
    feed: MesaFeed,
    preferences: Preferences,
    positions: Sequence[Position],
    event_key: EventKey,
) -> tuple[MultipleSuggestion, ...]:
    """Duplas e triplas sugeridas (as :data:`AUTO_KEEP` melhores de cada tamanho)."""
    min_ev = preferences.min_ev
    books = sorted(
        set(preferences.books)
        if preferences.books
        else {t.book for m in feed.matches for k in m.markets for t in k.targets}
    )
    found: dict[int, list[MultipleSuggestion]] = {size: [] for size in AUTO_SIZES}
    for book in books:
        pool = _book_legs(feed, book, min_ev, event_key)
        for size in AUTO_SIZES:
            for combo in itertools.combinations(pool, size):
                legs = [leg for leg, _ in combo]
                if multiple_problem(legs) is not None:
                    continue
                multiple = multiple_of(legs)
                if multiple.expected_value < min_ev:
                    continue
                decision = size_multiple(
                    multiple, positions, preferences.config, preferences.multiple_config
                )
                if decision.stake_pct <= 0.0:
                    continue
                growth = expected_log_growth(multiple.p, multiple.odds, decision.stake_pct)
                found[size].append(
                    MultipleSuggestion(decision, growth, tuple(label for _, label in combo))
                )
    out: list[MultipleSuggestion] = []
    for size in AUTO_SIZES:
        ranked = sorted(found[size], key=lambda s: (-s.growth, *_multiple_order(s)))
        out.extend(ranked[:AUTO_KEEP])
    return tuple(out)


# --------------------------------------------------------------------------- internos


def _best(quotes: Sequence[FeedQuote], index: int) -> FeedQuote | None:
    """Maior odd para o resultado ``index``; empate → casa com nome menor."""
    best: FeedQuote | None = None
    for q in quotes:
        if (
            best is None
            or q.odds[index] > best.odds[index]
            or (q.odds[index] == best.odds[index] and q.book < best.book)
        ):
            best = q
    return best


def _order(r: Recommendation) -> tuple[str, str, float, int]:
    return (r.match_id, r.market.value, -1e9 if r.line is None else r.line, r.outcome_index)


def _multiple_order(s: MultipleSuggestion) -> tuple[str, ...]:
    m = s.decision.multiple
    return (m.book, *(leg.match_id for leg in m.legs))


def _book_legs(
    feed: MesaFeed, book: str, min_ev: float, event_key: EventKey
) -> list[tuple[Leg, str]]:
    """Melhor seleção +EV de cada jogo em ``book`` (sem quartos), as AUTO_POOL de maior EV."""
    picks: list[tuple[float, Leg, str]] = []
    for match in feed.matches:
        event_id, round_id = event_key(match)
        best: tuple[float, Leg, str] | None = None
        for market in match.markets:
            if is_quarter_line(market.line):
                continue
            quote = next((t for t in market.targets if t.book == book), None)
            if quote is None:
                continue
            for index in range(len(market.outcomes)):
                p = market.p_used[index]
                odds = quote.odds[index]
                ev = p * odds - 1.0
                if ev < min_ev or (best is not None and ev <= best[0]):
                    continue
                leg = Leg(
                    match_id=match.match_id,
                    event_id=event_id,
                    round_id=round_id,
                    teams=(match.home, match.away),
                    book=book,
                    line=market.line,
                    p=p,
                    odds=odds,
                )
                best = (ev, leg, selection_label(match, market, index))
        if best is not None:
            picks.append(best)
    picks.sort(key=lambda x: (-x[0], x[1].match_id))
    return [(leg, label) for _, leg, label in picks[:AUTO_POOL]]
