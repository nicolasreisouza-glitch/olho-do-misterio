"""Steam / RLM (proxy): séries sintéticas determinísticas, causalidade e injeção de futuro."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from typing import Any

import numpy as np
import pytest

from evquant.core_contracts.errors import CausalityViolationError, NaiveDatetimeError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import MarketKey, MarketKind, MarketMoves, MoveKind, OddsQuote
from evquant.modeling_calibration.market_moves import (
    MovesConfig,
    analyse_moves,
    fair_probabilities,
)

KICKOFF = datetime(2026, 3, 10, 20, 0, tzinfo=UTC)
T_DEC = KICKOFF - timedelta(hours=1)
STEP = timedelta(minutes=10)
START = T_DEC - timedelta(hours=6)
N = 37  # START … T_DEC, de 10 em 10 min
X12 = MarketKey(kind=MarketKind.ONE_X_TWO)
OU = MarketKey(kind=MarketKind.OVER_UNDER, line=2.5)
CFG = MovesConfig(sharp_books=("sharp_a", "sharp_b"))
BASE = (0.45, 0.25, 0.30)
MOVE_AT = 18  # o Steam começa 3 h antes da decisão e dura 3 passos (30 min)

Path = Callable[[int], tuple[float, ...]]


def _ramp(k: int, start: int, steps: int) -> float:
    return min(1.0, max(0.0, (k - start) / steps))


def flat(k: int) -> tuple[float, ...]:
    return BASE


def away_by(total: float, *, start: int = MOVE_AT, steps: int = 3) -> Path:
    """O fora sobe ``total`` (o da casa desce o mesmo) em ``steps`` passos a partir de ``start``."""

    def path(k: int) -> tuple[float, ...]:
        d = total * _ramp(k, start, steps)
        return (BASE[0] - d, BASE[1], BASE[2] + d)

    return path


def quote(
    book: str,
    at: datetime,
    odds: tuple[float, ...],
    *,
    market: MarketKey = X12,
    **over: Any,
) -> OddsQuote:
    data: dict[str, Any] = {
        "match_id": "m1",
        "kickoff_utc": KICKOFF,
        "market": market,
        "book_id": book,
        "odds": odds,
        "source": "teste",
        "source_priority": 1,
        "ingestion_seq_id": 1,
        "source_ts_utc": None,
        "fetched_at_utc": at,
        "effective_ts_utc": at,
    }
    data.update(over)
    return OddsQuote(**data)


def series(
    book: str,
    path: Path,
    *,
    margin: Callable[[int], float] = lambda k: 1.05,
    market: MarketKey = X12,
    ks: range = range(N),
    start: datetime = START,
) -> list[OddsQuote]:
    return [
        quote(
            book,
            start + k * STEP,
            tuple(1.0 / (p * margin(k)) for p in path(k)),
            market=market,
        )
        for k in ks
    ]


def run(
    quotes: list[OddsQuote], *, config: MovesConfig = CFG, market: MarketKey = X12
) -> MarketMoves:
    return analyse_moves(
        quotes,
        match_id="m1",
        market=market,
        kickoff_utc=KICKOFF,
        t_decision_utc=T_DEC,
        config=config,
    )


def steam_market(soft_follow: float = 0.0) -> list[OddsQuote]:
    return [
        *series("sharp_a", away_by(0.04)),
        *series("sharp_b", away_by(0.04)),
        *series("soft_a", away_by(soft_follow)),
        *series("soft_b", away_by(soft_follow)),
    ]


class TestFairProbabilities:
    def test_sums_to_one_and_ignores_margin(self) -> None:
        odds = (2.0, 3.4, 3.9)
        fair = fair_probabilities(odds)
        assert math.fsum(fair) == pytest.approx(1.0, abs=1e-15)
        scaled = fair_probabilities(tuple(o / 1.07 for o in odds))
        assert scaled == pytest.approx(fair, abs=1e-15)

    def test_proportional_to_inverse_odds(self) -> None:
        fair = fair_probabilities((2.0, 4.0))
        assert fair == pytest.approx((2 / 3, 1 / 3), abs=1e-15)


class TestSteam:
    def test_fast_sharp_drop_without_soft_follow(self) -> None:
        moves = run(steam_market())
        assert moves.sharp_books == ("sharp_a", "sharp_b")
        assert moves.soft_books == ("soft_a", "soft_b")
        assert moves.snapshots == 4 * N
        assert moves.first_ts_utc == START
        assert moves.last_ts_utc == T_DEC
        assert moves.flags == ()
        assert len(moves.signals) == 1
        signal = moves.signals[0]
        assert signal.kind is MoveKind.STEAM
        assert signal.outcome == "away"
        assert signal.books == ("sharp_a", "sharp_b")
        assert signal.sharp_shift == pytest.approx(0.04, abs=1e-12)
        assert signal.soft_shift == pytest.approx(0.0, abs=1e-15)
        assert signal.consistency == 1.0
        assert signal.intensity == pytest.approx(0.04 / 0.06, abs=1e-12)
        # o episódio cobre o movimento e respeita a janela de 60 min
        assert signal.start_utc <= START + MOVE_AT * STEP
        assert signal.end_utc >= START + (MOVE_AT + 3) * STEP
        assert signal.end_utc - signal.start_utc <= timedelta(minutes=CFG.steam_max_minutes)

    def test_partial_soft_follow_lowers_intensity(self) -> None:
        signal = run(steam_market(soft_follow=0.01)).signals[0]
        assert signal.kind is MoveKind.STEAM
        assert signal.soft_shift == pytest.approx(0.01, abs=1e-12)
        assert signal.intensity == pytest.approx((0.04 / 0.06) * (1 - 0.25), abs=1e-12)

    @pytest.mark.parametrize("follow", [0.021, 0.04, 0.05])
    def test_soft_books_following_kill_the_signal(self, follow: float) -> None:
        moves = run(steam_market(soft_follow=follow))
        assert moves.signals == ()

    def test_without_soft_books_lag_is_full(self) -> None:
        quotes = [*series("sharp_a", away_by(0.04)), *series("sharp_b", away_by(0.04))]
        signal = run(quotes).signals[0]
        assert signal.soft_shift is None
        assert signal.intensity == pytest.approx(0.04 / 0.06, abs=1e-12)

    def test_intensity_saturates(self) -> None:
        quotes = [*series("sharp_a", away_by(0.08)), *series("sharp_b", away_by(0.08))]
        signal = run(quotes).signals[0]
        assert signal.intensity == 1.0

    def test_single_sharp_book_out_of_two_is_not_a_majority(self) -> None:
        quotes = [*series("sharp_a", away_by(0.04)), *series("sharp_b", flat)]
        assert run(quotes).signals == ()

    def test_two_of_three_sharp_books_corroborate(self) -> None:
        cfg = MovesConfig(sharp_books=("sharp_a", "sharp_b", "sharp_c"))
        quotes = [
            *series("sharp_a", away_by(0.04)),
            *series("sharp_b", flat),
            *series("sharp_c", away_by(0.03)),
        ]
        signal = run(quotes, config=cfg).signals[0]
        assert signal.books == ("sharp_a", "sharp_c")
        assert signal.sharp_shift == pytest.approx(0.035, abs=1e-12)

    def test_slow_drift_is_not_steam(self) -> None:
        quotes = [
            *series("sharp_a", away_by(0.04, start=0, steps=36)),
            *series("sharp_b", away_by(0.04, start=0, steps=36)),
        ]
        assert all(s.kind is not MoveKind.STEAM for s in run(quotes).signals)

    def test_margin_only_change_is_never_a_signal(self) -> None:
        def margin(k: int) -> float:
            return 1.03 + 0.05 * _ramp(k, MOVE_AT, 3)

        quotes = [
            *series("sharp_a", flat, margin=margin),
            *series("sharp_b", flat, margin=margin),
            *series("soft_a", flat),
        ]
        assert run(quotes).signals == ()

    def test_raw_odds_must_shorten(self) -> None:
        # a probabilidade justa sobe 2,2 p.p. mas a margem cai e a odd bruta do fora sobe
        def margin(k: int) -> float:
            return 1.08 if k <= MOVE_AT else 1.005

        path = away_by(0.022, steps=1)
        control = [*series("sharp_a", path), *series("sharp_b", path)]
        assert run(control).signals[0].kind is MoveKind.STEAM
        quotes = [*series("sharp_a", path, margin=margin), *series("sharp_b", path, margin=margin)]
        assert run(quotes).signals == ()

    def test_zigzag_is_not_consistent(self) -> None:
        def zigzag(k: int) -> tuple[float, ...]:
            d = 0.015 * ((k + 1) // 2) - 0.012 * (k // 2)
            return (BASE[0] - d, BASE[1], BASE[2] + d)

        def steady(k: int) -> tuple[float, ...]:
            d = 0.0075 * ((k + 1) // 2)  # sobe 0,75 p.p. num passo e fica no seguinte
            return (BASE[0] - d, BASE[1], BASE[2] + d)

        zig = run([*series("sharp_a", zigzag), *series("sharp_b", zigzag)])
        assert all(s.kind is not MoveKind.STEAM for s in zig.signals)
        ok = run([*series("sharp_a", steady), *series("sharp_b", steady)])
        assert any(s.kind is MoveKind.STEAM for s in ok.signals)

    def test_over_under_market(self) -> None:
        def over(k: int) -> tuple[float, ...]:
            d = 0.05 * _ramp(k, MOVE_AT, 2)
            return (0.5 + d, 0.5 - d)

        quotes = [
            *series("sharp_a", over, market=OU),
            *series("sharp_b", over, market=OU),
            *series("soft_a", lambda k: (0.5, 0.5), market=OU),
        ]
        signal = run(quotes, market=OU).signals[0]
        assert (signal.kind, signal.outcome) == (MoveKind.STEAM, "over")


class TestReverseLineMovement:
    def _market(self, soft_total: float) -> list[OddsQuote]:
        sharp = away_by(0.03, start=0, steps=36)
        soft = away_by(soft_total, start=0, steps=36)
        return [
            *series("sharp_a", sharp),
            *series("sharp_b", sharp),
            *series("soft_a", soft),
            *series("soft_b", soft),
            *series("soft_c", soft),
        ]

    def test_sharp_up_soft_down(self) -> None:
        moves = run(self._market(-0.03))
        assert [(s.kind, s.outcome) for s in moves.signals] == [(MoveKind.RLM, "away")]
        signal = moves.signals[0]
        assert signal.sharp_shift == pytest.approx(0.03, abs=1e-12)
        assert signal.soft_shift == pytest.approx(-0.03, abs=1e-12)
        assert signal.consistency == 1.0
        assert signal.intensity == pytest.approx(0.06 / 0.12, abs=1e-12)
        assert (signal.start_utc, signal.end_utc) == (START, T_DEC)

    @pytest.mark.parametrize("soft_total", [-0.01, 0.0, 0.03])
    def test_soft_not_clearly_opposite(self, soft_total: float) -> None:
        assert all(s.kind is not MoveKind.RLM for s in run(self._market(soft_total)).signals)

    def test_needs_soft_books(self) -> None:
        sharp = away_by(0.03, start=0, steps=36)
        quotes = [*series("sharp_a", sharp), *series("sharp_b", sharp)]
        assert run(quotes).signals == ()

    def test_sharp_move_too_small(self) -> None:
        sharp = away_by(0.01, start=0, steps=36)
        soft = away_by(-0.03, start=0, steps=36)
        quotes = [*series("sharp_a", sharp), *series("sharp_b", sharp), *series("soft_a", soft)]
        assert run(quotes).signals == ()


class TestDataSufficiency:
    def test_no_quotes(self) -> None:
        moves = run([])
        assert moves.snapshots == 0
        assert moves.first_ts_utc is None
        assert moves.last_ts_utc is None
        assert moves.sharp_books == ()
        assert moves.flags == (QualityFlag.MOVES_INSUFFICIENT_DATA,)

    def test_sharp_series_too_short(self) -> None:
        quotes = [
            *series("sharp_a", away_by(0.04), ks=range(MOVE_AT, MOVE_AT + 2)),
            *series("soft_a", flat),
        ]
        moves = run(quotes)
        assert moves.sharp_books == ()
        assert moves.soft_books == ("soft_a",)
        assert QualityFlag.MOVES_INSUFFICIENT_DATA in moves.flags
        assert moves.signals == ()

    def test_lookback_window(self) -> None:
        moves = run(
            steam_market(), config=MovesConfig(sharp_books=CFG.sharp_books, lookback_hours=2)
        )
        assert moves.first_ts_utc == T_DEC - timedelta(hours=2)
        assert moves.snapshots == 4 * 13
        assert moves.signals == ()  # o Steam foi há 3 h, fora da janela
        assert moves.lookback_hours == 2.0


class TestCausality:
    @pytest.mark.parametrize("delta", [timedelta(0), timedelta(seconds=1), timedelta(hours=3)])
    def test_decision_at_or_after_kickoff(self, delta: timedelta) -> None:
        with pytest.raises(CausalityViolationError):
            analyse_moves(
                steam_market(),
                match_id="m1",
                market=X12,
                kickoff_utc=KICKOFF,
                t_decision_utc=KICKOFF + delta,
                config=CFG,
            )

    def test_naive_times_rejected(self) -> None:
        with pytest.raises(NaiveDatetimeError):
            analyse_moves(
                [],
                match_id="m1",
                market=X12,
                kickoff_utc=KICKOFF,
                t_decision_utc=T_DEC.replace(tzinfo=None),
                config=CFG,
            )

    def test_injected_future_steam_is_invisible(self) -> None:
        clean = run([*series("sharp_a", flat), *series("sharp_b", flat), *series("soft_a", flat)])
        future = [
            quote(book, T_DEC + timedelta(minutes=m), (1.0 / 0.4, 1.0 / 0.25, 1.0 / 0.4))
            for book in ("sharp_a", "sharp_b")
            for m in (1, 10, 20, 30)
        ]
        dirty = run(
            [*future, *series("sharp_a", flat), *series("sharp_b", flat), *series("soft_a", flat)]
        )
        assert QualityFlag.FUTURE_EXCLUDED in dirty.flags
        assert QualityFlag.FUTURE_EXCLUDED not in clean.flags
        assert dirty.model_copy(update={"flags": clean.flags}) == clean
        assert dirty.last_ts_utc == T_DEC

    @pytest.mark.parametrize("seed", [20_261_211, 3, 42])
    def test_random_future_quotes_never_change_the_signals(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        base = steam_market(soft_follow=0.005)
        clean = run(base)
        injected = []
        for n in range(int(rng.integers(10, 40))):
            book = ("sharp_a", "sharp_b", "soft_a", "soft_b")[int(rng.integers(0, 4))]
            at = T_DEC + timedelta(seconds=float(rng.uniform(1.0, 3599.0)))
            probs = rng.dirichlet((4.0, 2.0, 3.0))
            odds = tuple(float(1.0 / (p * 1.05)) for p in probs)
            injected.append(quote(book, at, odds, ingestion_seq_id=1000 + n))
        order = rng.permutation(len(base) + len(injected))
        pool = [*base, *injected]
        dirty = run([pool[int(i)] for i in order])
        assert dirty.signals == clean.signals
        assert dirty.snapshots == clean.snapshots
        assert dirty.model_copy(update={"flags": clean.flags}) == clean

    def test_closing_quotes_ignored(self) -> None:
        clean = run([*series("sharp_a", flat), *series("sharp_b", flat)])
        closing = [
            quote(b, T_DEC - timedelta(minutes=m), (2.6, 4.0, 2.4), is_closing=True)
            for b in ("sharp_a", "sharp_b")
            for m in (25, 15, 5)
        ]
        assert run([*series("sharp_a", flat), *closing, *series("sharp_b", flat)]) == clean

    def test_other_matches_and_markets_ignored(self) -> None:
        clean = run([*series("sharp_a", flat), *series("sharp_b", flat)])
        noise = [
            q.model_copy(update={"match_id": "outro"})
            for q in [*series("sharp_a", away_by(0.05)), *series("sharp_b", away_by(0.05))]
        ]
        ou = series("sharp_a", lambda k: (0.5, 0.5), market=OU)
        assert run([*noise, *ou, *series("sharp_a", flat), *series("sharp_b", flat)]) == clean


class TestDeterminism:
    def test_order_of_quotes_is_irrelevant(self) -> None:
        base = steam_market(soft_follow=0.01)
        rng = np.random.default_rng(5)
        order = rng.permutation(len(base))
        assert run([base[int(i)] for i in order]) == run(base)

    def test_same_instant_priority_then_ingestion(self) -> None:
        at = START + (MOVE_AT + 3) * STEP
        steamy = (1.0 / (0.41 * 1.05), 1.0 / (0.25 * 1.05), 1.0 / (0.34 * 1.05))

        def market(extra: list[OddsQuote]) -> list[OddsQuote]:
            return [*series("sharp_a", flat), *series("sharp_b", flat), *extra]

        low_priority_steam = [
            quote(b, at, steamy, source_priority=0, ingestion_seq_id=9) for b in CFG.sharp_books
        ]
        high_priority_steam = [
            quote(b, at, steamy, source_priority=2, ingestion_seq_id=1) for b in CFG.sharp_books
        ]
        later_ingestion = [
            quote(b, at, steamy, source_priority=1, ingestion_seq_id=2) for b in CFG.sharp_books
        ]
        assert run(market(low_priority_steam)).signals == ()
        assert run(market(high_priority_steam)).signals[0].kind is MoveKind.STEAM
        assert run(market(later_ingestion)).signals[0].kind is MoveKind.STEAM

    def test_signals_sorted_by_start_kind_outcome(self) -> None:
        sharp_path = away_by(0.04)

        def soft_path(k: int) -> tuple[float, ...]:
            d = -0.03 * _ramp(k, 0, 36)
            return (BASE[0] - d, BASE[1], BASE[2] + d)

        moves = run(
            [
                *series("sharp_a", sharp_path),
                *series("sharp_b", sharp_path),
                *series("soft_a", soft_path),
            ]
        )
        keys = [(s.start_utc, s.kind.value, s.outcome) for s in moves.signals]
        assert keys == sorted(keys)
        assert {s.kind for s in moves.signals} == {MoveKind.STEAM, MoveKind.RLM}


class TestConfig:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"sharp_books": ()},
            {"sharp_books": ("a", "a")},
            {"min_snapshots": 1},
            {"lookback_hours": 0.0},
            {"steam_max_minutes": math.inf},
            {"intensity_scale": math.nan},
            {"min_consistency": 1.5},
            {"soft_lag_ratio": -0.1},
        ],
    )
    def test_rejects(self, kwargs: dict[str, Any]) -> None:
        with pytest.raises(ValueError, match=r"sharp_books|>=|tem de"):
            MovesConfig(**kwargs)
