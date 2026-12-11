"""Contexto do jogo: fadiga (<72 h, densidade, viagem), ausências ponderadas e anti-leakage."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from evquant.core_contracts.errors import CausalityViolationError, NaiveDatetimeError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import (
    AvailabilityStatus,
    ContextKind,
    MatchFixture,
    MatchResult,
    PlayerAvailability,
    PlayerMatchStats,
)
from evquant.modeling_calibration.context import (
    EARTH_RADIUS_KM,
    ContextConfig,
    ScheduleCoverage,
    compute_match_context,
    haversine_km,
    lambda_multipliers,
    with_lambda_base,
)

KICKOFF = datetime(2026, 3, 10, 20, 0, tzinfo=UTC)
T_DEC = KICKOFF - timedelta(hours=2)
FIXTURE = MatchFixture(
    match_id="m0", competition_id="liga", home_team_id="H", away_team_id="A", kickoff_utc=KICKOFF
)
FULL = ScheduleCoverage(start_utc=KICKOFF - timedelta(days=400), all_competitions=True)
NEAR = {"H": (38.7223, -9.1393), "A": (41.1579, -8.6291)}
FAR = {"H": (38.7223, -9.1393), "A": (55.7558, 37.6173)}
CFG = ContextConfig()

# Partilhas pensadas para dar números exatos: minutos 90/90/45/45 e envolvimento 3/1/0/2 em todos
# os jogos, logo as partilhas não dependem do decaimento (1/3, 1/3, 1/6, 1/6 e 1/2, 1/6, 0, 1/3).
PLAYERS = {"p1": (90, 3.0), "p2": (90, 1.0), "p3": (45, 0.0), "p4": (45, 2.0)}
MINUTE_SHARE = {"p1": 1 / 3, "p2": 1 / 3, "p3": 1 / 6, "p4": 1 / 6}
ATTACK_SHARE = {"p1": 0.5, "p2": 1 / 6, "p3": 0.0, "p4": 1 / 3}


def _result(
    match_id: str, home: str, away: str, kickoff: datetime, *, known_after: timedelta | None = None
) -> MatchResult:
    return MatchResult(
        match_id=match_id,
        competition_id="liga",
        home_team_id=home,
        away_team_id=away,
        kickoff_utc=kickoff,
        effective_ts_utc=kickoff + (known_after or timedelta(hours=2)),
        home_goals=1,
        away_goals=0,
    )


def _stats(
    team: str,
    days_before: list[int],
    *,
    attack_missing_in: int | None = None,
    known_after: timedelta | None = None,
) -> list[PlayerMatchStats]:
    rows: list[PlayerMatchStats] = []
    for n, days in enumerate(days_before):
        kickoff = KICKOFF - timedelta(days=days)
        for player, (minutes, involvement) in PLAYERS.items():
            rows.append(
                PlayerMatchStats(
                    match_id=f"s{team}{n}",
                    team_id=team,
                    player_id=f"{team}:{player}",
                    kickoff_utc=kickoff,
                    effective_ts_utc=kickoff + (known_after or timedelta(hours=3)),
                    source="teste",
                    minutes=minutes,
                    attack_involvement=None if n == attack_missing_in else involvement,
                )
            )
    return rows


def _availability(
    team: str,
    player: str,
    kind: ContextKind,
    status: AvailabilityStatus,
    *,
    at: datetime,
) -> PlayerAvailability:
    return PlayerAvailability(
        match_id=FIXTURE.match_id,
        team_id=team,
        player_id=f"{team}:{player}",
        kind=kind,
        status=status,
        kickoff_utc=KICKOFF,
        effective_ts_utc=at,
        source="teste",
    )


STATS_DAYS = [5, 12, 19, 26, 33]


class TestHaversine:
    def test_one_degree_on_equator(self) -> None:
        assert haversine_km((0.0, 0.0), (0.0, 1.0)) == pytest.approx(
            2 * math.pi * EARTH_RADIUS_KM / 360, rel=1e-12
        )

    def test_symmetric_and_zero(self) -> None:
        a, b = NEAR["H"], NEAR["A"]
        assert haversine_km(a, b) == pytest.approx(haversine_km(b, a), rel=1e-15)
        assert haversine_km(a, a) == 0.0
        assert 270.0 < haversine_km(a, b) < 280.0  # Lisboa–Porto ≈ 274 km

    def test_antipodes(self) -> None:
        assert haversine_km((0.0, 0.0), (0.0, 180.0)) == pytest.approx(
            math.pi * EARTH_RADIUS_KM, rel=1e-12
        )

    @pytest.mark.parametrize("point", [(91.0, 0.0), (0.0, 181.0), (math.nan, 0.0), (0.0, math.inf)])
    def test_rejects_invalid_coordinates(self, point: tuple[float, float]) -> None:
        with pytest.raises(ValueError, match="coordenadas"):
            haversine_km(point, (0.0, 0.0))


class TestFatigue:
    def test_short_rest_penalised_linearly_below_72h(self) -> None:
        schedule = [_result("r1", "H", "X", KICKOFF - timedelta(hours=48))]
        ctx = compute_match_context(
            FIXTURE, t_decision_utc=T_DEC, schedule=schedule, coverage=FULL, venues=NEAR
        ).context
        assert ctx.home.rest_hours == 48.0
        assert ctx.home.fatigue == pytest.approx(0.0015 * 24, abs=1e-15)
        assert ctx.home.attack_multiplier == pytest.approx(1 - 0.036, abs=1e-15)
        assert ctx.home.defence_multiplier == pytest.approx(1 + 0.5 * 0.036, abs=1e-15)

    @pytest.mark.parametrize("hours", [72, 96, 200])
    def test_rest_of_72h_or_more_is_free(self, hours: int) -> None:
        schedule = [_result("r1", "H", "X", KICKOFF - timedelta(hours=hours))]
        ctx = compute_match_context(
            FIXTURE, t_decision_utc=T_DEC, schedule=schedule, coverage=FULL, venues=NEAR
        ).context
        assert ctx.home.rest_hours == float(hours)
        assert ctx.home.fatigue == 0.0

    def test_no_previous_match_means_no_rest_value(self) -> None:
        ctx = compute_match_context(
            FIXTURE, t_decision_utc=T_DEC, schedule=[], coverage=FULL, venues=NEAR
        ).context
        assert ctx.home.rest_hours is None
        assert ctx.home.matches_window == 0
        assert ctx.home.fatigue == 0.0

    def test_density_above_baseline(self) -> None:
        schedule = [
            _result(f"r{d}", "H" if d % 2 else "X", "X" if d % 2 else "H", KICKOFF - timedelta(d))
            for d in (4, 6, 8, 10, 12)
        ]
        ctx = compute_match_context(
            FIXTURE, t_decision_utc=T_DEC, schedule=schedule, coverage=FULL, venues=NEAR
        ).context
        assert ctx.home.matches_window == 5
        assert ctx.home.rest_hours == 96.0
        assert ctx.home.fatigue == pytest.approx(0.02 * 2, abs=1e-15)

    def test_window_boundary_is_inclusive(self) -> None:
        edge = KICKOFF - timedelta(days=CFG.window_days)
        schedule = [
            _result("in", "H", "X", edge),
            _result("out", "H", "Y", edge - timedelta(seconds=1)),
        ]
        ctx = compute_match_context(
            FIXTURE, t_decision_utc=T_DEC, schedule=schedule, coverage=FULL, venues=NEAR
        ).context
        assert ctx.home.matches_window == 1

    def test_travel_only_for_the_away_team(self) -> None:
        ctx = compute_match_context(
            FIXTURE, t_decision_utc=T_DEC, schedule=[], coverage=FULL, venues=NEAR
        ).context
        km = haversine_km(NEAR["A"], NEAR["H"])
        assert ctx.home.travel_km == 0.0
        assert ctx.away.travel_km == pytest.approx(km, rel=1e-15)
        assert ctx.away.fatigue == pytest.approx(0.02 * km / 1000, rel=1e-12)
        assert ctx.home.fatigue == 0.0

    def test_travel_penalty_is_capped(self) -> None:
        ctx = compute_match_context(
            FIXTURE, t_decision_utc=T_DEC, schedule=[], coverage=FULL, venues=FAR
        ).context
        assert ctx.away.travel_km is not None
        assert ctx.away.travel_km > 3000.0
        assert ctx.away.fatigue == CFG.travel_penalty_cap

    def test_fatigue_cap_and_multiplier_clipping(self) -> None:
        cfg = ContextConfig(rest_penalty_per_hour=1.0, fatigue_cap=1.0)
        schedule = [_result("r1", "H", "X", KICKOFF - timedelta(hours=24))]
        ctx = compute_match_context(
            FIXTURE, t_decision_utc=T_DEC, schedule=schedule, coverage=FULL, venues=NEAR, config=cfg
        ).context
        assert ctx.home.fatigue == 1.0
        assert ctx.home.attack_multiplier == cfg.multiplier_floor
        assert ctx.home.defence_multiplier == cfg.multiplier_cap

    def test_default_fatigue_cap(self) -> None:
        schedule = [
            _result(f"r{h}", "A", "X", KICKOFF - timedelta(hours=h)) for h in (20, 60, 100, 140)
        ]
        cfg = ContextConfig(rest_penalty_per_hour=0.01)
        ctx = compute_match_context(
            FIXTURE, t_decision_utc=T_DEC, schedule=schedule, coverage=FULL, venues=FAR, config=cfg
        ).context
        # 0.01·52 + 0.02·1 + 0.04 = 0.58 > 0.15
        assert ctx.away.fatigue == CFG.fatigue_cap


class TestQualityFlags:
    def test_unknown_travel(self) -> None:
        for venues in (None, {"H": NEAR["H"]}):
            ctx = compute_match_context(
                FIXTURE, t_decision_utc=T_DEC, schedule=[], coverage=FULL, venues=venues
            ).context
            assert ctx.away.travel_km is None
            assert QualityFlag.TRAVEL_UNKNOWN in ctx.away.flags
            assert QualityFlag.TRAVEL_UNKNOWN not in ctx.home.flags
            assert ctx.away.fatigue == 0.0

    @pytest.mark.parametrize(
        ("coverage", "incomplete"),
        [
            (FULL, False),
            (
                ScheduleCoverage(start_utc=KICKOFF - timedelta(days=400), all_competitions=False),
                True,
            ),
            (ScheduleCoverage(start_utc=KICKOFF - timedelta(days=3), all_competitions=True), True),
            (
                ScheduleCoverage(start_utc=KICKOFF - timedelta(days=14), all_competitions=True),
                False,
            ),
        ],
    )
    def test_incomplete_context_window(self, coverage: ScheduleCoverage, incomplete: bool) -> None:
        ctx = compute_match_context(
            FIXTURE, t_decision_utc=T_DEC, schedule=[], coverage=coverage, venues=NEAR
        ).context
        for team in (ctx.home, ctx.away):
            assert (QualityFlag.CONTEXT_WINDOW_INCOMPLETE in team.flags) is incomplete

    def test_no_lineup_and_no_player_data(self) -> None:
        ctx = compute_match_context(
            FIXTURE, t_decision_utc=T_DEC, schedule=[], coverage=FULL, venues=NEAR
        ).context
        for team in (ctx.home, ctx.away):
            assert not team.lineup_confirmed
            assert QualityFlag.LINEUP_UNCONFIRMED in team.flags
            assert QualityFlag.PLAYER_DATA_MISSING in team.flags
            assert team.absent_minutes_share is None
            assert team.absent_attack_share is None
        assert QualityFlag.LINEUP_UNCONFIRMED in ctx.flags

    def test_too_few_stat_matches_is_player_data_missing(self) -> None:
        stats = _stats("H", STATS_DAYS[: CFG.min_team_matches - 1])
        ctx = compute_match_context(
            FIXTURE,
            t_decision_utc=T_DEC,
            schedule=[],
            coverage=FULL,
            venues=NEAR,
            player_stats=stats,
        ).context
        assert QualityFlag.PLAYER_DATA_MISSING in ctx.home.flags
        assert ctx.home.absent_minutes_share is None

    def test_missing_attack_involvement_keeps_minutes(self) -> None:
        stats = _stats("H", [*STATS_DAYS, 40], attack_missing_in=2)
        injury = _availability(
            "H", "p1", ContextKind.INJURY, AvailabilityStatus.OUT, at=T_DEC - timedelta(days=1)
        )
        ctx = compute_match_context(
            FIXTURE,
            t_decision_utc=T_DEC,
            schedule=[],
            coverage=FULL,
            venues=NEAR,
            player_stats=stats,
            availability=[injury],
        ).context
        # 6 jogos com minutos, 5 completos no ataque: ambos chegam ao mínimo
        assert ctx.home.absent_attack_share == pytest.approx(ATTACK_SHARE["p1"], abs=1e-12)
        assert QualityFlag.PLAYER_DATA_MISSING not in ctx.home.flags
        short = compute_match_context(
            FIXTURE,
            t_decision_utc=T_DEC,
            schedule=[],
            coverage=FULL,
            venues=NEAR,
            player_stats=_stats("H", STATS_DAYS, attack_missing_in=2),
            availability=[injury],
        ).context
        assert short.home.absent_minutes_share == pytest.approx(MINUTE_SHARE["p1"], abs=1e-12)
        assert short.home.absent_attack_share is None
        assert QualityFlag.PLAYER_DATA_MISSING in short.home.flags
        assert short.home.attack_multiplier == 1.0  # componente em falta fica neutra

    def test_stats_older_than_lookback_ignored(self) -> None:
        cfg = ContextConfig(stats_lookback_days=30)
        ctx = compute_match_context(
            FIXTURE,
            t_decision_utc=T_DEC,
            schedule=[],
            coverage=FULL,
            venues=NEAR,
            player_stats=_stats("H", STATS_DAYS),
            config=cfg,
        ).context
        assert QualityFlag.PLAYER_DATA_MISSING in ctx.home.flags  # só 4 dos 5 jogos na janela


class TestAbsences:
    def _ctx(
        self, availability: list[PlayerAvailability], *, config: ContextConfig = CFG
    ) -> tuple[float, float, float, float, bool]:
        team = compute_match_context(
            FIXTURE,
            t_decision_utc=T_DEC,
            schedule=[],
            coverage=FULL,
            venues=NEAR,
            player_stats=_stats("H", STATS_DAYS),
            availability=availability,
            config=config,
        ).context.home
        assert team.absent_minutes_share is not None
        assert team.absent_attack_share is not None
        return (
            team.absent_minutes_share,
            team.absent_attack_share,
            team.attack_multiplier,
            team.defence_multiplier,
            team.lineup_confirmed,
        )

    def test_nobody_out(self) -> None:
        assert self._ctx([]) == (0.0, 0.0, 1.0, 1.0, False)

    def test_out_player_weighted_by_minutes_and_attack(self) -> None:
        out = _availability(
            "H", "p1", ContextKind.INJURY, AvailabilityStatus.OUT, at=T_DEC - timedelta(days=2)
        )
        minutes, attack, att_mult, def_mult, confirmed = self._ctx([out])
        assert minutes == pytest.approx(1 / 3, abs=1e-12)
        assert attack == pytest.approx(0.5, abs=1e-12)
        assert att_mult == pytest.approx(1 - 0.35 * 0.5, abs=1e-12)
        assert def_mult == pytest.approx(1 + 0.25 / 3, abs=1e-12)
        assert not confirmed

    def test_creative_player_weighs_more_in_attack_than_minutes(self) -> None:
        out = _availability(
            "H", "p4", ContextKind.SUSPENSION, AvailabilityStatus.OUT, at=T_DEC - timedelta(days=2)
        )
        minutes, attack, *_ = self._ctx([out])
        assert minutes == pytest.approx(1 / 6, abs=1e-12)
        assert attack == pytest.approx(1 / 3, abs=1e-12)
        assert attack > minutes

    def test_doubtful_counts_half(self) -> None:
        doubt = _availability(
            "H", "p1", ContextKind.INJURY, AvailabilityStatus.DOUBTFUL, at=T_DEC - timedelta(1)
        )
        minutes, attack, *_ = self._ctx([doubt])
        assert minutes == pytest.approx(1 / 6, abs=1e-12)
        assert attack == pytest.approx(0.25, abs=1e-12)

    def test_confirmed_lineup_starters_bench_and_left_out(self) -> None:
        at = KICKOFF - timedelta(hours=3)
        lineup = [
            _availability("H", "p1", ContextKind.LINEUP, AvailabilityStatus.STARTING, at=at),
            _availability("H", "p2", ContextKind.LINEUP, AvailabilityStatus.STARTING, at=at),
            _availability("H", "p3", ContextKind.LINEUP, AvailabilityStatus.BENCH, at=at),
        ]
        minutes, attack, _, _, confirmed = self._ctx(lineup)
        bench = 1.0 - 25.0 / 45.0
        assert confirmed
        assert minutes == pytest.approx(MINUTE_SHARE["p3"] * bench + MINUTE_SHARE["p4"], abs=1e-12)
        assert attack == pytest.approx(ATTACK_SHARE["p4"], abs=1e-12)

    def test_lineup_overrides_earlier_injury(self) -> None:
        injury = _availability(
            "H", "p1", ContextKind.INJURY, AvailabilityStatus.OUT, at=T_DEC - timedelta(days=3)
        )
        lineup = [
            _availability("H", p, ContextKind.LINEUP, AvailabilityStatus.STARTING, at=T_DEC)
            for p in PLAYERS
        ]
        assert self._ctx([injury, *lineup])[:2] == (0.0, 0.0)

    def test_same_instant_lineup_beats_injury(self) -> None:
        at = T_DEC - timedelta(hours=1)
        records = [
            _availability("H", p, ContextKind.LINEUP, AvailabilityStatus.STARTING, at=at)
            for p in PLAYERS
        ]
        injury = _availability("H", "p1", ContextKind.INJURY, AvailabilityStatus.OUT, at=at)
        assert self._ctx([injury, *records])[:2] == (0.0, 0.0)
        assert self._ctx([*records, injury])[:2] == (0.0, 0.0)

    def test_other_match_or_team_ignored(self) -> None:
        other_match = PlayerAvailability(
            match_id="outro",
            team_id="H",
            player_id="H:p1",
            kind=ContextKind.INJURY,
            status=AvailabilityStatus.OUT,
            kickoff_utc=KICKOFF,
            effective_ts_utc=T_DEC - timedelta(days=1),
            source="teste",
        )
        away = _availability(
            "A", "p1", ContextKind.INJURY, AvailabilityStatus.OUT, at=T_DEC - timedelta(days=1)
        )
        assert self._ctx([other_match, away])[:2] == (0.0, 0.0)


class TestCausality:
    @pytest.mark.parametrize("delta", [timedelta(0), timedelta(minutes=1), timedelta(days=1)])
    def test_decision_at_or_after_kickoff_is_fatal(self, delta: timedelta) -> None:
        with pytest.raises(CausalityViolationError):
            compute_match_context(
                FIXTURE, t_decision_utc=KICKOFF + delta, schedule=[], coverage=FULL
            )

    def test_naive_decision_time_rejected(self) -> None:
        with pytest.raises(NaiveDatetimeError):
            compute_match_context(
                FIXTURE, t_decision_utc=T_DEC.replace(tzinfo=None), schedule=[], coverage=FULL
            )
        with pytest.raises(NaiveDatetimeError):
            ScheduleCoverage(start_utc=T_DEC.replace(tzinfo=None), all_competitions=True)

    def test_effective_ts_equal_to_decision_is_eligible(self) -> None:
        late = _result("r1", "H", "X", T_DEC - timedelta(hours=2), known_after=timedelta(hours=2))
        report = compute_match_context(
            FIXTURE, t_decision_utc=T_DEC, schedule=[late], coverage=FULL, venues=NEAR
        )
        assert report.future_excluded == 0
        assert report.context.home.rest_hours == 4.0

    def test_own_match_and_later_matches_never_used(self) -> None:
        own = _result(FIXTURE.match_id, "H", "A", KICKOFF - timedelta(hours=30))
        later = _result("depois", "H", "X", KICKOFF + timedelta(days=1))
        report = compute_match_context(
            FIXTURE, t_decision_utc=T_DEC, schedule=[own, later], coverage=FULL, venues=NEAR
        )
        assert report.context.home.rest_hours is None
        assert report.future_excluded == 0


def _baseline() -> tuple[list[MatchResult], list[PlayerMatchStats], list[PlayerAvailability]]:
    schedule = [
        _result("r1", "H", "X", KICKOFF - timedelta(hours=70)),
        _result("r2", "Y", "A", KICKOFF - timedelta(days=5)),
        _result("r3", "A", "H", KICKOFF - timedelta(days=9)),
    ]
    stats = _stats("H", STATS_DAYS) + _stats("A", STATS_DAYS)
    availability = [
        _availability(
            "H", "p2", ContextKind.INJURY, AvailabilityStatus.DOUBTFUL, at=T_DEC - timedelta(1)
        )
    ]
    return schedule, stats, availability


class TestAdversarialLeakage:
    """Registos com ``effective_ts > t_decision`` são injetados: o contexto tem de ser igual."""

    def _report(
        self,
        schedule: list[MatchResult],
        stats: list[PlayerMatchStats],
        availability: list[PlayerAvailability],
    ) -> tuple[object, int]:
        report = compute_match_context(
            FIXTURE,
            t_decision_utc=T_DEC,
            schedule=schedule,
            coverage=FULL,
            venues=NEAR,
            availability=availability,
            player_stats=stats,
        )
        return report.context, report.future_excluded

    def test_future_result_of_a_recent_match_is_invisible(self) -> None:
        schedule, stats, availability = _baseline()
        clean, excluded = self._report(schedule, stats, availability)
        assert excluded == 0
        # jogo 3 h antes da decisão cujo resultado só fica conhecido 1 min depois dela
        leak = _result(
            "leak", "H", "Z", T_DEC - timedelta(hours=3), known_after=timedelta(hours=3, minutes=1)
        )
        dirty, excluded = self._report([*schedule, leak], stats, availability)
        assert dirty == clean
        assert excluded == 1

    def test_future_injury_and_lineup_are_invisible(self) -> None:
        schedule, stats, availability = _baseline()
        clean, _ = self._report(schedule, stats, availability)
        future = [
            _availability(
                "H", "p1", ContextKind.INJURY, AvailabilityStatus.OUT, at=T_DEC + timedelta(1e-3)
            ),
            _availability(
                "A",
                "p4",
                ContextKind.LINEUP,
                AvailabilityStatus.BENCH,
                at=T_DEC + timedelta(hours=1),
            ),
        ]
        dirty, excluded = self._report(schedule, stats, [*availability, *future])
        assert dirty == clean
        assert excluded == 2

    def test_late_published_player_stats_are_invisible(self) -> None:
        schedule, stats, availability = _baseline()
        clean, _ = self._report(schedule, stats, availability)
        late = _stats("H", [1], known_after=timedelta(days=1, hours=1))
        assert all(s.effective_ts_utc > T_DEC for s in late)
        dirty, excluded = self._report(schedule, [*stats, *late], availability)
        assert dirty == clean
        assert excluded == len(late)

    @pytest.mark.parametrize("seed", [20_261_211, 7, 1234])
    def test_random_injections_never_change_the_context(self, seed: int) -> None:
        rng = np.random.default_rng(seed)
        schedule, stats, availability = _baseline()
        clean, _ = self._report(schedule, stats, availability)
        injected_results: list[MatchResult] = []
        injected_avail: list[PlayerAvailability] = []
        for n in range(int(rng.integers(5, 15))):
            # kickoff antes da decisão, resultado conhecido depois (entre 1 s e o kickoff)
            kick = T_DEC - timedelta(hours=float(rng.uniform(0.5, 100.0)))
            delay = (T_DEC - kick) + timedelta(seconds=float(rng.uniform(1.0, 7200.0)))
            team = ("H", "A")[int(rng.integers(0, 2))]
            injected_results.append(_result(f"x{n}", team, f"Q{n}", kick, known_after=delay))
            player = ("p1", "p2", "p3", "p4")[int(rng.integers(0, 4))]
            status = (AvailabilityStatus.OUT, AvailabilityStatus.DOUBTFUL)[int(rng.integers(0, 2))]
            at = T_DEC + timedelta(seconds=float(rng.uniform(1.0, 7000.0)))
            injected_avail.append(_availability(team, player, ContextKind.INJURY, status, at=at))
        dirty, excluded = self._report(
            [*injected_results, *schedule], stats, [*availability, *injected_avail]
        )
        assert dirty == clean
        assert excluded == len(injected_results) + len(injected_avail)

    def test_input_order_is_irrelevant(self) -> None:
        schedule, stats, availability = _baseline()
        clean, _ = self._report(schedule, stats, availability)
        rng = np.random.default_rng(99)
        order = rng.permutation(len(stats))
        shuffled = [stats[int(i)] for i in order]
        dirty, _ = self._report(schedule[::-1], shuffled, availability[::-1])
        assert dirty == clean


class TestLambdaAdjustment:
    def test_multipliers_cross_attack_and_defence(self) -> None:
        schedule, stats, availability = _baseline()
        out = _availability(
            "A", "p1", ContextKind.INJURY, AvailabilityStatus.OUT, at=T_DEC - timedelta(1)
        )
        ctx = compute_match_context(
            FIXTURE,
            t_decision_utc=T_DEC,
            schedule=schedule,
            coverage=FULL,
            venues=FAR,
            availability=[*availability, out],
            player_stats=stats,
        ).context
        lam, mu = lambda_multipliers(ctx)
        assert lam == ctx.home.attack_multiplier * ctx.away.defence_multiplier
        assert mu == ctx.away.attack_multiplier * ctx.home.defence_multiplier
        assert ctx.adjusted_lambdas() is None
        based = with_lambda_base(ctx, 1.6, 1.1)
        assert based.lambda_home_base == 1.6
        assert based.lambda_away_base == 1.1
        assert based.home == ctx.home
        assert based.away == ctx.away
        adjusted = based.adjusted_lambdas()
        assert adjusted is not None
        assert adjusted[0] == pytest.approx(1.6 * lam, rel=1e-15)
        assert adjusted[1] == pytest.approx(1.1 * mu, rel=1e-15)
        assert mu < 1.0  # fora cansado (viagem longa) e sem p1: ataca menos


class TestConfigValidation:
    @pytest.mark.parametrize(
        "kwargs",
        [
            {"window_days": 0},
            {"window_days": 61},
            {"density_baseline": -1},
            {"min_team_matches": 0},
            {"stats_lookback_days": 0},
            {"rest_reference_hours": 0.0},
            {"stats_half_life_days": math.nan},
            {"bench_expected_minutes": -1.0},
            {"rest_penalty_per_hour": -0.1},
            {"fatigue_cap": 1.5},
            {"doubtful_availability": math.inf},
            {"multiplier_floor": 0.0},
            {"multiplier_floor": 1.1},
            {"multiplier_cap": 0.9},
        ],
    )
    def test_rejects(self, kwargs: dict[str, float]) -> None:
        with pytest.raises(ValueError, match=r"tem de|em \[|>=|inválidos"):
            ContextConfig(**kwargs)  # type: ignore[arg-type]
