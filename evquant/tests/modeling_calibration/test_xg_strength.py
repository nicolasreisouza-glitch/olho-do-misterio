"""Forças xG: recuperação de forças relativas, degradação explícita e anti-leakage."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from evquant.core_contracts.errors import ModelFitError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import TeamMatchXg
from evquant.modeling_calibration import xg_strength as xs

START = datetime(2024, 8, 1, 15, 0, tzinfo=UTC)
LAG = timedelta(hours=4)
PLAIN = xs.XgConfig(xi_per_day=0.0)


def pair(
    k: int,
    home: str,
    away: str,
    kickoff: datetime,
    values: tuple[float | None, float | None, float | None, float | None],
    *,
    effective: datetime | None = None,
) -> list[TeamMatchXg]:
    """Duas linhas coerentes de um jogo: ``values = (npxG casa, npxG fora, xGOT casa, fora)``."""
    xh, xa, gh, ga = values
    eff = effective or kickoff + LAG
    common = {"match_id": f"m{k}", "kickoff_utc": kickoff, "effective_ts_utc": eff, "source": "s"}
    return [
        TeamMatchXg(
            team_id=home,
            opponent_id=away,
            is_home=True,
            npxg_for=xh,
            npxg_against=xa,
            xgot_for=gh,
            xgot_against=ga,
            **common,  # type: ignore[arg-type]
        ),
        TeamMatchXg(
            team_id=away,
            opponent_id=home,
            is_home=False,
            npxg_for=xa,
            npxg_against=xh,
            xgot_for=ga,
            xgot_against=gh,
            **common,  # type: ignore[arg-type]
        ),
    ]


def synthetic(
    seed: int = 11, n: int = 12, seasons: int = 4, xgot: bool = True
) -> tuple[list[TeamMatchXg], np.ndarray, np.ndarray, datetime]:
    rng = np.random.default_rng(seed)
    teams = [f"t{i:02d}" for i in range(n)]
    att = rng.normal(0.0, 0.3, n)
    att -= att.mean()
    de = rng.normal(0.0, 0.25, n)
    de -= de.mean()
    rows: list[TeamMatchXg] = []
    k = 0
    for season in range(seasons):
        for i in range(n):
            for j in range(n):
                if i == j:
                    continue
                k += 1
                kickoff = START + timedelta(days=season * 365 + k % 300)
                lh = 1.5 * math.exp(att[i] - de[j])
                la = 1.1 * math.exp(att[j] - de[i])
                xh, xa = rng.gamma(20, lh / 20), rng.gamma(20, la / 20)
                gh = rng.gamma(10, 0.4 * lh / 10) if xgot else None
                ga = rng.gamma(10, 0.4 * la / 10) if xgot else None
                rows += pair(k, teams[i], teams[j], kickoff, (xh, xa, gh, ga))
    return rows, att, de, START + timedelta(days=seasons * 365)


@pytest.mark.parametrize("seed", [11, 19])
def test_relative_strengths_are_recovered(seed: int) -> None:
    rows, att, de, end = synthetic(seed)
    strengths = xs.xg_strengths(rows, t_decision_utc=end, config=PLAIN)
    assert strengths.available
    assert strengths.flags == ()
    assert strengths.rows_used == len(rows)
    for venue in (strengths.home, strengths.away):
        assert float(np.corrcoef(np.log(venue.attack), att)[0, 1]) > 0.95
        assert float(np.corrcoef(np.log(venue.concede), -de)[0, 1]) > 0.95
    assert strengths.league_home_npxg == pytest.approx(1.5, rel=0.1)
    assert strengths.league_away_npxg == pytest.approx(1.1, rel=0.1)


def test_match_ratios_combine_attack_and_concession() -> None:
    rows, att, de, end = synthetic()
    strengths = xs.xg_strengths(rows, t_decision_utc=end, config=PLAIN)
    ratios = xs.xg_match_ratios(strengths, "t00", "t01")
    hi, ai = strengths.index("t00"), strengths.index("t01")
    assert hi is not None
    assert ai is not None
    assert ratios.available
    assert ratios.home == pytest.approx(strengths.home.attack[hi] * strengths.away.concede[ai])
    assert ratios.away == pytest.approx(strengths.away.attack[ai] * strengths.home.concede[hi])
    assert ratios.home == pytest.approx(math.exp(att[0] - de[1]), rel=0.15)
    with pytest.raises(ValueError, match="iguais"):
        xs.xg_match_ratios(strengths, "t00", "t00")


def test_shrinkage_pulls_thin_teams_to_the_league_mean() -> None:
    kickoff = START
    rows = pair(1, "a", "b", kickoff, (3.0, 0.5, None, None))
    rows += pair(2, "b", "a", kickoff + timedelta(days=7), (1.0, 1.0, None, None))
    end = kickoff + timedelta(days=30)
    light = xs.xg_strengths(rows, t_decision_utc=end, config=xs.XgConfig(prior_matches=0.5))
    heavy = xs.xg_strengths(rows, t_decision_utc=end, config=xs.XgConfig(prior_matches=50.0))
    a = light.index("a")
    assert a is not None
    assert abs(heavy.home.attack[a] - 1.0) < abs(light.home.attack[a] - 1.0)
    ratios = xs.xg_match_ratios(light, "a", "b")
    assert QualityFlag.INSUFFICIENT_HISTORY in ratios.flags  # 1 jogo < min_matches


def test_missing_xgot_degrades_to_npxg_only() -> None:
    rows, *_, end = synthetic(xgot=False)
    strengths = xs.xg_strengths(rows, t_decision_utc=end, config=PLAIN)
    assert QualityFlag.XGOT_MISSING in strengths.flags
    assert strengths.available
    no_kappa = xs.xg_strengths(
        rows, t_decision_utc=end, config=xs.XgConfig(xi_per_day=0.0, xgot_weight=0.0)
    )
    assert np.array_equal(strengths.home.attack, no_kappa.home.attack)
    assert QualityFlag.XGOT_MISSING not in no_kappa.flags


def test_missing_npxg_degrades_explicitly() -> None:
    rows = pair(1, "a", "b", START, (None, None, 1.0, 0.5))
    strengths = xs.xg_strengths(rows, t_decision_utc=START + timedelta(days=1), config=PLAIN)
    assert not strengths.available
    assert {QualityFlag.XG_MISSING, QualityFlag.INSUFFICIENT_HISTORY} <= set(strengths.flags)
    ratios = xs.xg_match_ratios(strengths, "a", "b")
    assert (ratios.home, ratios.away, ratios.available) == (1.0, 1.0, False)
    assert QualityFlag.XG_MISSING in ratios.flags


def test_partial_npxg_flags_but_still_uses_the_rest() -> None:
    rows, *_, end = synthetic(n=6, seasons=1)
    rows[0] = rows[0].model_copy(update={"npxg_for": None})
    strengths = xs.xg_strengths(rows, t_decision_utc=end, config=PLAIN)
    assert QualityFlag.XG_MISSING in strengths.flags
    assert strengths.rows_used == len(rows) - 1


def test_no_rows_at_all_is_neutral() -> None:
    strengths = xs.xg_strengths([], t_decision_utc=START, config=PLAIN)
    assert not strengths.available
    ratios = xs.xg_match_ratios(strengths, "a", "b")
    assert not ratios.available


def test_unknown_team_is_neutral_with_flag() -> None:
    rows, *_, end = synthetic(n=6, seasons=1)
    strengths = xs.xg_strengths(rows, t_decision_utc=end, config=PLAIN)
    ratios = xs.xg_match_ratios(strengths, "t00", "nova")
    assert not ratios.available
    assert QualityFlag.INSUFFICIENT_HISTORY in ratios.flags


def test_future_xg_never_enters() -> None:
    rows, *_, end = synthetic(n=6, seasons=2)
    t_dec = end - timedelta(days=200)
    past = [r for r in rows if r.effective_ts_utc <= t_dec]
    # Adversário: jogo já disputado mas cujo xG só aparece depois de t_dec, com valores absurdos.
    late = pair(
        99_999,
        "t00",
        "t01",
        t_dec - timedelta(days=1),
        (9.0, 0.0, 9.0, 0.0),
        effective=t_dec + timedelta(seconds=1),
    )
    base = xs.xg_strengths(past, t_decision_utc=t_dec, config=PLAIN)
    leaky = xs.xg_strengths([*rows, *late], t_decision_utc=t_dec, config=PLAIN)
    assert np.array_equal(base.home.attack, leaky.home.attack)
    assert np.array_equal(base.away.concede, leaky.away.concede)
    assert leaky.future_excluded == len(rows) - len(past) + 2
    assert QualityFlag.FUTURE_EXCLUDED in leaky.flags
    assert leaky.max_input_effective_ts_utc is not None
    assert leaky.max_input_effective_ts_utc <= t_dec


def test_time_decay_weights_recent_matches() -> None:
    early = pair(1, "a", "b", START, (3.0, 1.0, None, None))
    late = pair(2, "a", "b", START + timedelta(days=300), (0.5, 1.0, None, None))
    filler = pair(3, "b", "a", START + timedelta(days=301), (1.0, 1.0, None, None))
    end = START + timedelta(days=302)
    rows = early + late + filler
    flat = xs.xg_strengths(rows, t_decision_utc=end, config=xs.XgConfig(xi_per_day=0.0))
    decayed = xs.xg_strengths(rows, t_decision_utc=end, config=xs.XgConfig(xi_per_day=0.02))
    a = flat.index("a")
    assert a is not None
    assert decayed.home.attack[a] < flat.home.attack[a]


def test_inconsistent_pairs_are_rejected() -> None:
    rows = pair(1, "a", "b", START, (1.0, 0.5, None, None))
    bad = rows[1].model_copy(update={"npxg_for": 0.9})
    with pytest.raises(ValueError, match="contraditórias"):
        xs.xg_strengths([rows[0], bad], t_decision_utc=START + timedelta(days=1))
    with pytest.raises(ValueError, match="repetidas"):
        xs.xg_strengths([*rows, rows[0]], t_decision_utc=START + timedelta(days=1))
    flipped = rows[1].model_copy(update={"is_home": True})
    with pytest.raises(ValueError, match="incoerentes"):
        xs.xg_strengths([rows[0], flipped], t_decision_utc=START + timedelta(days=1))


@pytest.mark.parametrize(
    "kwargs",
    [{"xi_per_day": -1.0}, {"prior_matches": 0.0}, {"xgot_weight": 1.5}, {"min_matches": 0}],
)
def test_config_validation(kwargs: dict[str, float]) -> None:
    with pytest.raises(ValueError, match="tem de"):
        xs.XgConfig(**kwargs)  # type: ignore[arg-type]


def test_blend_goal_rates_is_a_log_space_mix() -> None:
    ratios = xs.XgRatios(home=1.2, away=0.8, available=True, flags=())
    lam, mu, omega = xs.blend_goal_rates(
        1.6, 1.0, base_home=1.5, base_away=1.1, ratios=ratios, weight=0.25
    )
    assert omega == 0.25
    assert lam == pytest.approx(1.6**0.75 * (1.5 * 1.2) ** 0.25, rel=1e-15)
    assert mu == pytest.approx(1.0**0.75 * (1.1 * 0.8) ** 0.25, rel=1e-15)
    same = xs.blend_goal_rates(1.6, 1.0, base_home=1.5, base_away=1.1, ratios=ratios, weight=0.0)
    assert same == (1.6, 1.0, 0.0)
    off = xs.XgRatios(home=1.0, away=1.0, available=False, flags=(QualityFlag.XG_MISSING,))
    assert xs.blend_goal_rates(1.6, 1.0, base_home=1.5, base_away=1.1, ratios=off, weight=0.5) == (
        1.6,
        1.0,
        0.0,
    )
    with pytest.raises(ModelFitError):
        xs.blend_goal_rates(0.0, 1.0, base_home=1.5, base_away=1.1, ratios=ratios, weight=0.5)
    with pytest.raises(ValueError, match="weight"):
        xs.blend_goal_rates(1.6, 1.0, base_home=1.5, base_away=1.1, ratios=ratios, weight=1.5)
