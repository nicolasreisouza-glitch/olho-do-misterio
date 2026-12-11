"""Walk-forward OOS: cada previsão usa só o passado e só conta depois de o resultado existir."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from evquant.core_contracts.errors import CausalityViolationError
from evquant.core_contracts.schemas import MatchResult
from evquant.modeling_calibration import dixon_coles as dc
from evquant.modeling_calibration.market_blend import oos_performance
from evquant.modeling_calibration.walk_forward import (
    ONE_X_TWO,
    PastMarket,
    walk_forward_oos,
)

START = datetime(2024, 8, 3, 14, 0, tzinfo=UTC)
CONFIG = dc.DCConfig(min_matches=30, min_team_matches=4)


def league(
    seed: int = 3, n: int = 8, rounds: int = 28
) -> tuple[list[MatchResult], list[PastMarket]]:
    rng = np.random.default_rng(seed)
    teams = [f"t{i}" for i in range(n)]
    att = rng.normal(0.0, 0.3, n)
    de = rng.normal(0.0, 0.25, n)
    results: list[MatchResult] = []
    markets: list[PastMarket] = []
    k = 0
    for r in range(rounds):
        order = rng.permutation(n)
        day = START + timedelta(days=7 * r)
        for g in range(n // 2):
            i, j = int(order[2 * g]), int(order[2 * g + 1])
            lam = math.exp(0.1 + 0.25 + att[i] - de[j])
            mu = math.exp(0.1 + att[j] - de[i])
            matrix = dc.score_matrix(lam, mu, -0.1)
            flat = matrix.probabilities.ravel()
            hg, ag = divmod(int(rng.choice(flat.size, p=flat / flat.sum())), matrix.max_goals + 1)
            kickoff = day + timedelta(hours=g % 3)
            k += 1
            results.append(
                MatchResult(
                    match_id=f"m{k:04d}",
                    competition_id="syn",
                    home_team_id=teams[i],
                    away_team_id=teams[j],
                    kickoff_utc=kickoff,
                    effective_ts_utc=kickoff + timedelta(hours=3),
                    home_goals=hg,
                    away_goals=ag,
                )
            )
            fair = dc.market_probabilities(matrix, ONE_X_TWO).probabilities
            markets.append(
                PastMarket(
                    match_id=f"m{k:04d}",
                    kickoff_utc=kickoff,
                    effective_ts_utc=kickoff - timedelta(hours=1),
                    p_market_fair=(fair[0], fair[1], fair[2]),
                )
            )
    return results, markets


def test_observations_are_causal_and_reproducible() -> None:
    results, markets = league()
    end = results[-1].effective_ts_utc
    walk = walk_forward_oos(results, markets, t_decision_utc=end, config=CONFIG)
    assert walk.observations
    assert walk.skipped_prior > 0  # primeiras jornadas: histórico insuficiente → sem observações
    by_id = {r.match_id: r for r in results}
    for obs in walk.observations:
        assert obs.predicted_at_utc < obs.kickoff_utc < obs.result_effective_ts_utc
        assert math.fsum(obs.p_model) == pytest.approx(1.0, abs=1e-12)
        result = by_id[obs.match_id]
        expected = (
            0
            if result.home_goals > result.away_goals
            else (1 if result.home_goals == result.away_goals else 2)
        )
        assert obs.outcome == expected
    # Reprodução independente de uma observação: ajuste só com o passado desse dia.
    obs = walk.observations[len(walk.observations) // 2]
    day = obs.kickoff_utc.date()
    t_fit = min(m.effective_ts_utc for m in markets if m.kickoff_utc.date() == day)
    past = [r for r in results if r.effective_ts_utc <= t_fit]
    refit = dc.fit_dixon_coles(past, t_decision_utc=t_fit, config=CONFIG).fit
    result = by_id[obs.match_id]
    pred = dc.predict_match(
        refit,
        result.home_team_id,
        result.away_team_id,
        kickoff_utc=result.kickoff_utc,
        t_decision_utc=obs.predicted_at_utc,
    )
    assert dc.market_probabilities(pred.matrix, ONE_X_TWO).probabilities == obs.p_model


def test_unknown_results_never_enter() -> None:
    results, markets = league()
    cut = results[len(results) // 2].effective_ts_utc
    walk = walk_forward_oos(results, markets, t_decision_utc=cut, config=CONFIG)
    assert all(o.result_effective_ts_utc <= cut for o in walk.observations)
    # Adversário: resultados posteriores a cut alterados para 9-0 não mudam nada.
    poisoned = [
        r.model_copy(update={"home_goals": 9, "away_goals": 0}) if r.effective_ts_utc > cut else r
        for r in results
    ]
    again = walk_forward_oos(poisoned, markets, t_decision_utc=cut, config=CONFIG)
    assert again.observations == walk.observations
    perf = oos_performance(walk.observations, t_decision_utc=cut)
    assert perf.n == len(walk.observations)


def test_markets_after_decision_or_kickoff_are_excluded() -> None:
    results, markets = league()
    with pytest.raises(CausalityViolationError):
        PastMarket("x", START, START, (0.4, 0.3, 0.3))
    cut = results[-1].effective_ts_utc
    late = [m for m in markets if m.effective_ts_utc > cut]
    assert late == []
    walk = walk_forward_oos(results, markets[:5], t_decision_utc=cut, config=CONFIG)
    assert walk.observations == ()  # só jogos da primeira jornada: sem histórico


def test_model_is_competitive_with_a_noisy_market() -> None:
    results, markets = league(seed=9, rounds=40)
    rng = np.random.default_rng(1)
    noisy = []
    for m in markets:
        p = rng.dirichlet(25.0 * np.array(m.p_market_fair))
        noisy.append(
            PastMarket(
                m.match_id,
                m.kickoff_utc,
                m.effective_ts_utc,
                (float(p[0]), float(p[1]), float(p[2])),
            )
        )
    end = results[-1].effective_ts_utc
    walk = walk_forward_oos(results, noisy, t_decision_utc=end, config=CONFIG)
    perf = oos_performance(walk.observations, t_decision_utc=end)
    assert perf.n > 50
    assert perf.model_log_loss is not None
    assert perf.model_log_loss < 1.15
    assert walk.last_fit is not None
    assert walk.last_fit.converged


def test_context_adjustment_is_applied_causally() -> None:
    results, markets = league()
    end = results[-1].effective_ts_utc
    plain = walk_forward_oos(results, markets, t_decision_utc=end, config=CONFIG)
    seen: list[tuple[str, datetime]] = []

    def adjust(result: MatchResult, at: datetime) -> tuple[float, float]:
        assert at < result.kickoff_utc  # o contexto é pedido antes do jogo
        seen.append((result.match_id, at))
        return (1.0, 1.0)

    neutral = walk_forward_oos(results, markets, t_decision_utc=end, config=CONFIG, adjust=adjust)
    assert neutral.observations == plain.observations
    assert len(seen) >= len(plain.observations)

    def tired_home(result: MatchResult, at: datetime) -> tuple[float, float]:
        return (0.8, 1.1)

    tilted = walk_forward_oos(
        results, markets, t_decision_utc=end, config=CONFIG, adjust=tired_home
    )
    assert len(tilted.observations) == len(plain.observations)
    for a, b in zip(plain.observations, tilted.observations, strict=True):
        assert b.p_model[0] < a.p_model[0]  # casa com menos golos esperados ganha menos
        assert b.p_model[2] > a.p_model[2]
