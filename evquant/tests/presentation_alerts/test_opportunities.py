"""«Oportunidades do Dia»: cartões simples, selo de confiança e múltiplas automáticas sobre a demo
``mesa-feed/3`` (paridade com ``recommend``/``autoMultiples`` em ``app/quant.test.mjs``)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import pytest

from evquant.core_contracts.errors import InvalidRiskConfigError
from evquant.core_contracts.schemas import FeedMatch, MesaFeed
from evquant.presentation_alerts.feed import read_feed_json
from evquant.presentation_alerts.opportunities import (
    AUTO_KEEP,
    NO_CONTEXT,
    SIGNAL_AGAINST,
    Preferences,
    auto_multiples,
    format_line,
    market_label,
    recommend,
    selection_label,
    signed_line,
)
from evquant.risk_bankroll.multiples import Position, multiple_problem

ROOT = Path(__file__).resolve().parents[2]
DEMO = ROOT / "app" / "examples" / "mesa-feed-demo-sintetico.json"


def key(match: FeedMatch) -> tuple[str, str]:
    return match.match_id, match.match_id.split(":")[1]


def raw_demo() -> dict[str, Any]:
    data: dict[str, Any] = json.loads(DEMO.read_text())
    return data


def feed_of(raw: dict[str, Any]) -> MesaFeed:
    return read_feed_json(json.dumps(raw))


def boosted(factor: float = 1.15) -> dict[str, Any]:
    """Demo com as odds alvo subidas: muitas seleções com valor (para múltiplas)."""
    raw = copy.deepcopy(raw_demo())
    for match in raw["matches"]:
        for market in match["markets"]:
            for target in market["targets"]:
                target["odds"] = [round(o * factor, 3) for o in target["odds"]]
    return raw


class TestLabels:
    @pytest.mark.parametrize(("value", "text"), [(2.5, "2,5"), (1.0, "1"), (-0.25, "0,25"),
                                                 (0.0, "0"), (3.75, "3,75")])  # fmt: skip
    def test_format_line(self, value: float, text: str) -> None:
        assert format_line(value) == text

    @pytest.mark.parametrize(("value", "text"), [(-0.25, "−0,25"), (0.5, "+0,5"), (0.0, "0")])
    def test_signed_line(self, value: float, text: str) -> None:
        assert signed_line(value) == text

    def test_selection_and_market_labels(self) -> None:
        feed = feed_of(raw_demo())
        match = feed.matches[0]
        by_kind = {m.market.value: m for m in match.markets}
        assert selection_label(match, by_kind["1X2"], 0) == f"{match.home} vence"
        assert selection_label(match, by_kind["1X2"], 1) == "Empate"
        assert selection_label(match, by_kind["OU"], 1) == "Menos de 2,5 golos"
        ah = by_kind["AH"]
        assert selection_label(match, ah, 0) == f"{match.home} {signed_line(ah.line or 0.0)} (AH)"
        assert (
            selection_label(match, ah, 1) == f"{match.away} {signed_line(-(ah.line or 0.0))} (AH)"
        )
        assert market_label(by_kind["1X2"]) == "Resultado final (1X2)"
        assert market_label(by_kind["OU"]) == "Total de golos 2,5"


class TestRecommend:
    def test_cards_have_value_and_are_sorted(self) -> None:
        feed = feed_of(boosted())
        recs = recommend(feed, Preferences(), [], key)
        assert recs
        assert all(r.mode == "book" for r in recs)
        growths = [r.growth for r in recs]
        assert growths == sorted(growths, reverse=True)
        for r in recs:
            assert r.book is not None
            assert r.odds is not None
            assert r.expected_value is not None
            assert r.expected_value >= 0.02
            assert r.p_implied == 1.0 / r.odds
            assert r.edge == r.p_used - r.p_implied
            assert r.min_odds == 1.02 / r.p_used
            assert 0.0 < r.stake_pct <= 0.02
        assert {r.kelly_mode for r in recs} == {"binary", "distribution"}

    def test_best_book_wins(self) -> None:
        feed = feed_of(boosted())
        for r in recommend(feed, Preferences(), [], key):
            match = next(m for m in feed.matches if m.match_id == r.match_id)
            market = next(k for k in match.markets if k.market is r.market and k.line == r.line)
            assert r.odds == max(t.odds[r.outcome_index] for t in market.targets)

    def test_min_odds_mode_when_my_books_have_no_value(self) -> None:
        raw = boosted()
        for match in raw["matches"]:
            for market in match["markets"]:
                extra = copy.deepcopy(market["targets"][0])
                extra["book"] = "minha_casa"
                extra["odds"] = [max(1.01, round(o / 1.6, 3)) for o in extra["odds"]]
                market["targets"].append(extra)
        feed = feed_of(raw)
        recs = recommend(feed, Preferences(books=("minha_casa",)), [], key)
        assert recs
        assert all(r.mode == "min_odds" for r in recs)
        for r in recs:
            assert r.book is None
            assert r.odds is None
            assert r.stake_pct == 0.0
            assert r.ref_book != "minha_casa"
            assert r.ref_expected_value >= 0.02
            assert r.ref_odds >= r.min_odds

    def test_positions_reduce_stake(self) -> None:
        feed = feed_of(boosted())
        top = recommend(feed, Preferences(), [], key)[0]
        crowded = [Position((top.event_id, "outro"), (top.round_id,), 0.025)]
        again = next(
            r
            for r in recommend(feed, Preferences(), crowded, key)
            if (r.match_id, r.market, r.line, r.outcome_index)
            == (top.match_id, top.market, top.line, top.outcome_index)
        )
        assert again.stake_pct < top.stake_pct
        assert "capped_event" in again.adjustments or "correlation_reduced" in again.adjustments

    def test_invalid_min_ev(self) -> None:
        with pytest.raises(InvalidRiskConfigError):
            Preferences(min_ev=1.5)


class TestConfidence:
    def test_levels_follow_flags(self) -> None:
        recs = recommend(feed_of(boosted()), Preferences(), [], key)
        assert {r.confidence for r in recs} >= {"alta", "media"}
        for r in recs:
            assert (r.confidence == "alta") == (r.reasons == ())

    def test_stale_quote_is_low(self) -> None:
        raw = boosted()
        for match in raw["matches"]:
            for market in match["markets"]:
                for target in market["targets"]:
                    target["flags"] = ["stale"]
        recs = recommend(feed_of(raw), Preferences(), [], key)
        assert recs
        assert all(r.confidence == "baixa" for r in recs)
        assert all(r.reasons[0] == "Odds possivelmente desatualizadas" for r in recs)

    def test_missing_context_is_medium(self) -> None:
        raw = boosted()
        for match in raw["matches"]:
            match["context"] = None
        recs = recommend(feed_of(raw), Preferences(), [], key)
        assert recs
        assert all(NO_CONTEXT in r.reasons for r in recs)
        assert all(r.confidence in {"media", "baixa"} for r in recs)

    def test_signal_against_is_low(self) -> None:
        feed = feed_of(boosted(1.4))
        recs = recommend(feed, Preferences(), [], key)
        against = [r for r in recs if SIGNAL_AGAINST in r.reasons]
        assert against
        assert all(r.confidence == "baixa" for r in against)


class TestAutoMultiples:
    def test_suggestions_are_valid_and_sorted(self) -> None:
        feed = feed_of(boosted(1.25))
        suggestions = auto_multiples(feed, Preferences(), [], key)
        assert suggestions
        sizes = [len(s.decision.multiple.legs) for s in suggestions]
        assert sizes == sorted(sizes)
        assert set(sizes) <= {2, 3}
        for size in (2, 3):
            group = [s for s in suggestions if len(s.decision.multiple.legs) == size]
            assert len(group) <= AUTO_KEEP
            assert [s.growth for s in group] == sorted((s.growth for s in group), reverse=True)
        for s in suggestions:
            m = s.decision.multiple
            assert multiple_problem(m.legs) is None
            assert m.expected_value >= 0.02
            assert 0.0 < s.decision.stake_pct <= 0.01
            assert len(s.selections) == len(m.legs)

    def test_only_chosen_books(self) -> None:
        feed = feed_of(boosted(1.25))
        suggestions = auto_multiples(feed, Preferences(books=("soft_a",)), [], key)
        assert suggestions
        assert {s.decision.multiple.book for s in suggestions} == {"soft_a"}

    def test_open_multiple_shrinks_new_ones(self) -> None:
        feed = feed_of(boosted(1.25))
        first = auto_multiples(feed, Preferences(), [], key)[0]
        legs = first.decision.multiple.legs
        held = [Position(tuple(leg.event_id for leg in legs), (legs[0].round_id,), 0.03)]
        after = auto_multiples(feed, Preferences(), held, key)
        same = [s for s in after if s.decision.multiple.legs == legs]
        assert not same or same[0].decision.stake_pct < first.decision.stake_pct
