"""Planeador puro do plano gratuito: bandas, ritmo mensal, reserva e tarefas com TTL."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from evquant.core_contracts.errors import ConfigurationError
from evquant.ingestion_cache.collection_plan import (
    Job,
    JobBudget,
    JobSkip,
    LeagueOddsState,
    OddsBand,
    OddsPlan,
    OddsPolicy,
    OddsSkip,
    pacing_cap,
    plan_odds_snapshots,
    quota_period_bounds,
    select_jobs,
)

NOW = datetime(2026, 12, 16, 12, 0, tzinfo=UTC)  # meio do período de dezembro
H = timedelta(hours=1)


def state(
    sport: str, *taus: timedelta, last: timedelta | None = None, order: int = 0
) -> LeagueOddsState:
    return LeagueOddsState(
        sport_key=sport,
        kickoffs_utc=tuple(NOW + t for t in taus),
        last_snapshot_utc=None if last is None else NOW - last,
        order=order,
    )


def plan(
    states: list[LeagueOddsState],
    *,
    used: int = 0,
    limit: int = 500,
    reserve: int = 60,
    cost: int = 1,
    now: datetime = NOW,
    max_per_cycle: int | None = None,
) -> OddsPlan:
    return plan_odds_snapshots(
        states,
        now,
        policy=OddsPolicy(),
        cost=cost,
        used=used,
        limit=limit,
        reserve=reserve,
        max_per_cycle=max_per_cycle,
    )


class TestPolicy:
    def test_default_bands_and_horizon(self) -> None:
        policy = OddsPolicy()
        assert policy.horizon == timedelta(hours=36)
        assert [b.name for b in policy.bands] == ["fecho", "curta", "media", "longa"]
        assert policy.band_for(timedelta(minutes=75)).name == "fecho"  # type: ignore[union-attr]
        assert policy.band_for(timedelta(minutes=76)).name == "curta"  # type: ignore[union-attr]
        assert policy.band_for(timedelta(hours=36)).name == "longa"  # type: ignore[union-attr]
        assert policy.band_for(timedelta(hours=36, seconds=1)) is None
        assert policy.band_for(timedelta(0)) is None

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"bands": ()},
            {
                "bands": (
                    OddsBand("a", 2 * H, H, 0, True),
                    OddsBand("b", H, H, 1, False),
                )
            },
            {"bands": (OddsBand("a", H, timedelta(0), 0, True),)},
            {"bands": (OddsBand("a", H, H, 0, True), OddsBand("a", 2 * H, H, 1, False))},
            {"burst_fraction": 1.5},
            {"burst_fraction": float("nan")},
            {"reset_day": 29},
            {"reset_day": True},
        ],
    )
    def test_invalid_policies(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ConfigurationError):
            OddsPolicy(**kwargs)  # type: ignore[arg-type]


class TestPeriodAndPacing:
    def test_period_bounds_with_reset_day(self) -> None:
        assert quota_period_bounds(NOW, 1) == (
            datetime(2026, 12, 1, tzinfo=UTC),
            datetime(2027, 1, 1, tzinfo=UTC),
        )
        assert quota_period_bounds(datetime(2026, 12, 3, tzinfo=UTC), 10) == (
            datetime(2026, 11, 10, tzinfo=UTC),
            datetime(2026, 12, 10, tzinfo=UTC),
        )
        assert quota_period_bounds(datetime(2027, 1, 5, tzinfo=UTC), 15)[0] == datetime(
            2026, 12, 15, tzinfo=UTC
        )

    def test_pacing_grows_linearly_with_burst(self) -> None:
        start, end = datetime(2026, 12, 1, tzinfo=UTC), datetime(2027, 1, 1, tzinfo=UTC)

        def cap(now: datetime) -> int:
            return pacing_cap(
                limit=500,
                reserve=60,
                period_start_utc=start,
                period_end_utc=end,
                now_utc=now,
                burst_fraction=0.15,
            )

        assert cap(start) == 66  # 15 % de 440
        assert cap(start + (end - start) / 2) == 286  # 66 + 220
        assert cap(end) == 440  # nunca toca na reserva
        with pytest.raises(ConfigurationError):
            pacing_cap(
                limit=10,
                reserve=10,
                period_start_utc=start,
                period_end_utc=end,
                now_utc=start,
                burst_fraction=0.1,
            )


class TestOddsPlan:
    def test_band_order_and_fresh_and_no_games(self) -> None:
        result = plan(
            [
                state("soccer_epl", 20 * H, order=0),
                state("soccer_spain_la_liga", timedelta(minutes=50), order=1),
                state("soccer_italy_serie_a", 2 * H, last=30 * timedelta(minutes=1), order=2),
                state("soccer_france_ligue_one", 40 * H, order=3),
                state("soccer_germany_bundesliga", -H, order=4),
            ]
        )
        assert [p.sport_key for p in result.selected] == ["soccer_spain_la_liga", "soccer_epl"]
        assert result.selected[0].band.name == "fecho"
        assert result.selected[1].band.name == "longa"
        reasons = {s.sport_key: s.reason for s in result.skipped}
        assert reasons == {
            "soccer_italy_serie_a": OddsSkip.FRESH,
            "soccer_france_ligue_one": OddsSkip.NO_GAMES,
            "soccer_germany_bundesliga": OddsSkip.NO_GAMES,
        }

    def test_pacing_blocks_normal_but_reserve_serves_closing(self) -> None:
        start_of_month = datetime(2026, 12, 1, 6, 0, tzinfo=UTC)
        cap = plan([], now=start_of_month).pacing_cap
        result = plan(
            [
                LeagueOddsState("soccer_epl", (start_of_month + 20 * H,), None, 0),
                LeagueOddsState("soccer_spain_la_liga", (start_of_month + H,), None, 1),
            ],
            used=cap,
            now=start_of_month,
        )
        assert [p.sport_key for p in result.selected] == ["soccer_spain_la_liga"]
        assert result.skipped[0].reason is OddsSkip.PACING

    def test_quota_exhausted_even_for_high_priority(self) -> None:
        result = plan([state("soccer_epl", H)], used=500)
        assert result.selected == ()
        assert result.skipped[0].reason is OddsSkip.QUOTA
        normal = plan([state("soccer_epl", 20 * H)], used=440)
        assert normal.skipped[0].reason is OddsSkip.QUOTA  # útil esgotado (só resta a reserva)

    def test_never_snapshotted_and_most_overdue_first(self) -> None:
        result = plan(
            [
                state("a", 20 * H, last=13 * H, order=0),
                state("b", 20 * H, last=20 * H, order=1),
                state("c", 20 * H, order=2),
            ],
            max_per_cycle=2,
        )
        assert [p.sport_key for p in result.selected] == ["c", "b"]
        assert result.skipped[-1].reason is OddsSkip.MAX_PER_CYCLE

    def test_cost_and_inputs_validated(self) -> None:
        with pytest.raises(ValueError, match="cost"):
            plan([state("a", H)], cost=0)
        with pytest.raises(ValueError, match="repetidas"):
            plan([state("a", H), state("a", 2 * H)])
        with pytest.raises(ValueError, match="used"):
            plan([state("a", H)], used=-1)
        two = plan([state("a", H), state("b", 2 * H)], cost=2, used=497)
        assert [p.sport_key for p in two.selected] == ["a"]


def job(key: str, **over: object) -> Job:
    data: dict[str, object] = {
        "source": "api_football",
        "key": key,
        "label": key,
        "priority": 1,
        "ttl": 4 * H,
    }
    data.update(over)
    return Job(**data)  # type: ignore[arg-type]


class TestSelectJobs:
    def test_fresh_backoff_budget_and_order(self) -> None:
        jobs = [
            job("fresh", last_success_utc=NOW - H),
            job("stale", last_success_utc=NOW - 10 * H),
            job("never"),
            job("failed", last_failure_utc=NOW - H, failure_backoff=24 * H),
            job("lineup", priority=0, high_priority=True),
            job("low", priority=3),
        ]
        result = select_jobs(jobs, NOW, budgets={"api_football": JobBudget(3, 1)})
        assert [j.key for j in result.selected] == ["lineup", "never"]
        reasons = {s.job.key: s.reason for s in result.skipped}
        assert reasons == {
            "fresh": JobSkip.FRESH,
            "failed": JobSkip.BACKOFF,
            "stale": JobSkip.BUDGET,
            "low": JobSkip.BUDGET,
        }

    def test_backoff_ends_and_success_after_failure_clears_it(self) -> None:
        old = job("a", last_failure_utc=NOW - 25 * H, failure_backoff=24 * H)
        healed = job(
            "b",
            last_failure_utc=NOW - 2 * H,
            last_success_utc=NOW - 5 * H + timedelta(hours=4, minutes=30),
            failure_backoff=24 * H,
            ttl=H,
        )
        result = select_jobs([old, healed], NOW, budgets={"api_football": JobBudget(10)})
        assert [j.key for j in result.selected] == ["a"]
        assert result.skipped[0].reason is JobSkip.FRESH

    def test_missing_budget_and_duplicates(self) -> None:
        with pytest.raises(ConfigurationError):
            select_jobs([job("a")], NOW, budgets={})
        with pytest.raises(ValueError, match="repetidas"):
            select_jobs([job("a"), job("a")], NOW, budgets={"api_football": JobBudget(1)})
        with pytest.raises(ValueError, match="ttl"):
            job("x", ttl=timedelta(0))
