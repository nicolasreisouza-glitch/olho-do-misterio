"""Dixon-Coles: recuperação de parâmetros, fallbacks, invariantes da matriz e anti-leakage."""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import optimize

from evquant.core_contracts.errors import CausalityViolationError, ModelFitError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import MarketKey, MarketKind, MatchResult
from evquant.modeling_calibration import dixon_coles as dc
from evquant.risk_bankroll.settlement import outcome_probabilities

# Liga sintética determinística: parâmetros verdadeiros conhecidos.
START = datetime(2023, 8, 1, 15, 0, tzinfo=UTC)
RESULT_LAG = timedelta(hours=3)


@dataclass(frozen=True, slots=True)
class League:
    teams: tuple[str, ...]
    attack: NDArray[np.float64]
    defence: NDArray[np.float64]
    intercept: float
    home_advantage: float
    rho: float
    results: tuple[MatchResult, ...]
    end: datetime


def make_league(
    *, n_teams: int = 20, seasons: int = 3, seed: int = 7, competition: str = "syn.league"
) -> League:
    rng = np.random.default_rng(seed)
    teams = tuple(f"t{i:02d}" for i in range(n_teams))
    attack = rng.normal(0.0, 0.3, n_teams)
    attack -= attack.mean()
    defence = rng.normal(0.0, 0.25, n_teams)
    defence -= defence.mean()
    c, h, rho = 0.1, 0.25, -0.12
    results: list[MatchResult] = []
    k = 0
    for season in range(seasons):
        for i in range(n_teams):
            for j in range(n_teams):
                if i == j:
                    continue
                lam = math.exp(c + h + attack[i] - defence[j])
                mu = math.exp(c + attack[j] - defence[i])
                probs = dc.score_matrix(lam, mu, rho).probabilities
                flat = probs.ravel()
                cell = int(rng.choice(flat.size, p=flat / flat.sum()))
                home_goals, away_goals = divmod(cell, probs.shape[0])
                kickoff = START + timedelta(days=season * 365 + (k % 280), hours=k % 5)
                k += 1
                results.append(
                    MatchResult(
                        match_id=f"m{k:05d}",
                        competition_id=competition,
                        home_team_id=teams[i],
                        away_team_id=teams[j],
                        kickoff_utc=kickoff,
                        effective_ts_utc=kickoff + RESULT_LAG,
                        home_goals=home_goals,
                        away_goals=away_goals,
                    )
                )
    end = START + timedelta(days=seasons * 365)
    return League(teams, attack, defence, c, h, rho, tuple(results), end)


@pytest.fixture(scope="module")
def league() -> League:
    return make_league()


ONE_X_TWO = MarketKey(kind=MarketKind.ONE_X_TWO)
PLAIN = dc.DCConfig(xi_per_day=0.0, ridge=0.0)


def fit(league: League, **kwargs: object) -> dc.DCFitReport:
    config = kwargs.pop("config", PLAIN)
    assert isinstance(config, dc.DCConfig)
    return dc.fit_dixon_coles(league.results, t_decision_utc=league.end, config=config)


# --------------------------------------------------------------------------- configuração


@pytest.mark.parametrize(
    "kwargs",
    [
        {"xi_per_day": -0.1},
        {"xi_per_day": math.nan},
        {"ridge": -1.0},
        {"rho_bounds": (0.1, -0.1)},
        {"rho_bounds": (-1.5, 0.2)},
        {"strength_bound": 0.0},
        {"min_matches": 0},
        {"min_team_matches": -1},
        {"max_iter": 0},
        {"convergence_gtol": 0.0},
    ],
)
def test_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError, match=r"tem de|>="):
        dc.DCConfig(**kwargs)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- recuperação


@pytest.mark.parametrize("seed", [7, 11, 23])
def test_parameter_recovery_on_synthetic_league(seed: int) -> None:
    league = make_league(seed=seed)
    report = fit(league)
    model = report.fit
    assert report.problems == ()
    assert model.status is dc.FitStatus.FITTED
    assert model.converged
    assert abs(model.intercept - league.intercept) < 0.05
    assert abs(model.home_advantage - league.home_advantage) < 0.08
    assert abs(model.rho - league.rho) < 0.08
    for estimate, truth in ((model.attack, league.attack), (model.defence, league.defence)):
        assert float(np.sqrt(np.mean((estimate - truth) ** 2))) < 0.13
        assert float(np.corrcoef(estimate, truth)[0, 1]) > 0.9
        assert abs(float(estimate.sum())) < 1e-9  # identificação: soma zero


def test_fit_is_deterministic_and_read_only(league: League) -> None:
    first, second = fit(league).fit, fit(league).fit
    assert np.array_equal(first.attack, second.attack)
    assert (first.intercept, first.rho, first.objective) == (
        second.intercept,
        second.rho,
        second.objective,
    )
    with pytest.raises(ValueError, match="read-only"):
        first.attack[0] = 1.0


def test_analytic_gradient_matches_finite_differences(league: League) -> None:
    data, teams, _ = dc._prepare(league.results, league.end, dc.DCConfig())
    objective = dc._Objective(data, 1e-3)
    rng = np.random.default_rng(3)
    theta = rng.normal(0.0, 0.1, 3 + 2 * (len(teams) - 1))
    theta[2] = -0.05

    def value(t: NDArray[np.float64]) -> float:
        return float(objective(t)[0])

    def gradient(t: NDArray[np.float64]) -> NDArray[np.float64]:
        return objective(t)[1]

    error = optimize.check_grad(value, gradient, theta)
    assert error < 1e-5


def test_time_decay_downweights_old_matches(league: League) -> None:
    plain = fit(league).fit
    decayed = fit(league, config=dc.DCConfig(xi_per_day=0.01)).fit
    assert plain.weight_sum == pytest.approx(len(league.results))
    assert decayed.weight_sum < 0.2 * len(league.results)
    assert decayed.converged


def test_time_decay_tracks_a_change_in_strength() -> None:
    base = make_league(seasons=3, seed=5)
    cut = base.end - timedelta(days=365)
    boosted = [
        r.model_copy(update={"home_goals": r.home_goals + 2})
        if r.home_team_id == "t00" and r.kickoff_utc >= cut
        else r
        for r in base.results
    ]
    flat = dc.fit_dixon_coles(boosted, t_decision_utc=base.end, config=PLAIN).fit
    recent = dc.fit_dixon_coles(
        boosted, t_decision_utc=base.end, config=dc.DCConfig(xi_per_day=0.01, ridge=0.0)
    ).fit
    index = recent.team_index("t00")
    assert index is not None
    assert recent.attack[index] > flat.attack[index] + 0.1


# --------------------------------------------------------------------------- fallbacks


def test_non_convergence_without_previous_falls_back_to_prior(league: League) -> None:
    report = fit(league, config=dc.DCConfig(xi_per_day=0.0, max_iter=1))
    model = report.fit
    assert report.problems  # nunca silencioso: os motivos vêm no relatório
    assert model.status is dc.FitStatus.FALLBACK_PRIOR
    assert not model.converged
    assert {QualityFlag.MODEL_NOT_CONVERGED, QualityFlag.MODEL_FALLBACK_PRIOR} <= set(model.flags)
    assert not model.attack.any()
    assert not model.defence.any()
    assert model.rho == 0.0
    assert model.objective is None
    home = np.mean([r.home_goals for r in league.results])
    away = np.mean([r.away_goals for r in league.results])
    assert math.exp(model.intercept) == pytest.approx(away)
    assert math.exp(model.intercept + model.home_advantage) == pytest.approx(home)


def test_non_convergence_reuses_last_converged_fit(league: League) -> None:
    earlier = league.end - timedelta(days=30)
    previous = dc.fit_dixon_coles(league.results, t_decision_utc=earlier, config=PLAIN).fit
    report = dc.fit_dixon_coles(
        league.results,
        t_decision_utc=league.end,
        config=dc.DCConfig(max_iter=1),
        previous=previous,
    )
    model = report.fit
    assert report.problems
    assert model.status is dc.FitStatus.FALLBACK_PREVIOUS
    assert {QualityFlag.MODEL_NOT_CONVERGED, QualityFlag.MODEL_FALLBACK_PREVIOUS} <= set(
        model.flags
    )
    assert np.array_equal(model.attack, previous.attack)
    assert model.rho == previous.rho
    # A informação continua a ser a do ajuste anterior (as-of mais antigo, nunca "rejuvenescido").
    assert model.t_decision_utc == previous.t_decision_utc
    assert model.max_input_effective_ts_utc == previous.max_input_effective_ts_utc


def test_fallback_never_uses_a_non_converged_previous(league: League) -> None:
    earlier = league.end - timedelta(days=30)
    bad = dc.fit_dixon_coles(
        league.results, t_decision_utc=earlier, config=dc.DCConfig(max_iter=1)
    ).fit
    report = dc.fit_dixon_coles(
        league.results, t_decision_utc=league.end, config=dc.DCConfig(max_iter=1), previous=bad
    )
    assert report.fit.status is dc.FitStatus.FALLBACK_PRIOR


def test_insufficient_history_returns_prior_with_reason(league: League) -> None:
    few = league.results[:10]
    report = dc.fit_dixon_coles(few, t_decision_utc=league.end, config=PLAIN)
    assert report.fit.status is dc.FitStatus.FALLBACK_PRIOR
    assert QualityFlag.INSUFFICIENT_HISTORY in report.fit.flags
    assert "min_matches" in report.problems[0]


def test_fit_errors(league: League) -> None:
    with pytest.raises(ModelFitError):
        dc.fit_dixon_coles(league.results, t_decision_utc=league.results[0].kickoff_utc)
    other = league.results[0].model_copy(update={"competition_id": "outra", "match_id": "x"})
    with pytest.raises(ValueError, match="competição"):
        dc.fit_dixon_coles([*league.results, other], t_decision_utc=league.end)
    with pytest.raises(ValueError, match="repetido"):
        dc.fit_dixon_coles([*league.results, league.results[0]], t_decision_utc=league.end)


# --------------------------------------------------------------------------- anti-leakage


def test_future_results_never_change_the_fit(league: League) -> None:
    t_dec = league.end - timedelta(days=200)
    clean = [r for r in league.results if r.effective_ts_utc <= t_dec]
    # Adversário: resultados absurdos (9-0) com kickoff ANTES de t_dec mas conhecidos depois,
    # e resultados reais do futuro. Nenhum pode entrar.
    poisoned = [
        r.model_copy(
            update={
                "match_id": f"late-{r.match_id}",
                "home_goals": 9,
                "away_goals": 0,
                "effective_ts_utc": t_dec + timedelta(seconds=1),
            }
        )
        for r in clean[-30:]
    ]
    future = [r for r in league.results if r.effective_ts_utc > t_dec]
    base = dc.fit_dixon_coles(clean, t_decision_utc=t_dec, config=PLAIN).fit
    leaky = dc.fit_dixon_coles([*clean, *poisoned, *future], t_decision_utc=t_dec, config=PLAIN)
    model = leaky.fit
    assert np.array_equal(model.attack, base.attack)
    assert model.rho == base.rho
    assert model.future_excluded == len(poisoned) + len(future)
    assert QualityFlag.FUTURE_EXCLUDED in model.flags
    assert model.max_input_effective_ts_utc is not None
    assert model.max_input_effective_ts_utc <= t_dec


def test_previous_fit_from_the_future_is_rejected(league: League) -> None:
    later = fit(league).fit
    with pytest.raises(CausalityViolationError):
        dc.fit_dixon_coles(
            league.results, t_decision_utc=league.end - timedelta(days=1), previous=later
        )


def test_prediction_requires_decision_before_kickoff(league: League) -> None:
    model = fit(league).fit
    kickoff = league.end + timedelta(days=2)
    with pytest.raises(CausalityViolationError):
        dc.predict_match(model, "t00", "t01", kickoff_utc=kickoff, t_decision_utc=kickoff)
    with pytest.raises(CausalityViolationError):  # ajuste com informação posterior à decisão
        dc.predict_match(
            model,
            "t00",
            "t01",
            kickoff_utc=kickoff,
            t_decision_utc=league.end - timedelta(hours=1),
        )


# --------------------------------------------------------------------------- previsão


def test_prediction_flags_unknown_and_thin_teams(league: League) -> None:
    model = fit(league).fit
    kickoff = league.end + timedelta(days=2)
    known = dc.predict_match(model, "t00", "t01", kickoff_utc=kickoff, t_decision_utc=league.end)
    assert QualityFlag.INSUFFICIENT_HISTORY not in known.flags
    unknown = dc.predict_match(model, "t00", "nova", kickoff_utc=kickoff, t_decision_utc=league.end)
    assert QualityFlag.INSUFFICIENT_HISTORY in unknown.flags
    thin_cfg = dataclasses.replace(PLAIN, min_team_matches=10_000)
    thin = dc.fit_dixon_coles(league.results, t_decision_utc=league.end, config=thin_cfg).fit
    assert set(thin.thin_teams()) == set(league.teams)
    flagged = dc.predict_match(thin, "t00", "t01", kickoff_utc=kickoff, t_decision_utc=league.end)
    assert QualityFlag.INSUFFICIENT_HISTORY in flagged.flags


def test_expected_goals_follow_the_parametrisation(league: League) -> None:
    model = fit(league).fit
    lam, mu, complete = dc.expected_goals(model, "t03", "t08")
    i, j = model.team_index("t03"), model.team_index("t08")
    assert i is not None
    assert j is not None
    assert complete
    c, h = model.intercept, model.home_advantage
    assert lam == pytest.approx(math.exp(c + h + model.attack[i] - model.defence[j]), rel=1e-15)
    assert mu == pytest.approx(math.exp(c + model.attack[j] - model.defence[i]), rel=1e-15)
    with pytest.raises(ValueError, match="iguais"):
        dc.expected_goals(model, "t03", "t03")


def test_rho_is_projected_when_infeasible_for_the_match(league: League) -> None:
    model = dataclasses.replace(fit(league).fit, rho=-0.95)
    kickoff = league.end + timedelta(days=2)
    pred = dc.predict_match(model, "t00", "t01", kickoff_utc=kickoff, t_decision_utc=league.end)
    assert QualityFlag.RHO_CLAMPED in pred.flags
    lam, mu = pred.lambda_home, pred.lambda_away
    rho = pred.matrix.rho
    assert min(1 - lam * mu * rho, 1 + lam * rho, 1 + mu * rho, 1 - rho) >= 0.01 - 1e-12


@pytest.mark.parametrize(
    ("rho", "lam", "mu", "changed"),
    [
        (-0.1, 1.4, 1.1, False),
        (-0.9, 1.4, 1.5, True),
        (0.8, 1.6, 1.2, True),
        (0.0, 5.0, 0.1, False),
    ],
)
def test_feasible_rho(rho: float, lam: float, mu: float, changed: bool) -> None:
    value, clamped = dc.feasible_rho(rho, lam, mu)
    assert clamped is changed
    assert (value == rho) is not changed
    assert min(1 - lam * mu * value, 1 + lam * value, 1 + mu * value, 1 - value) > 0.0


# --------------------------------------------------------------------------- matriz


@pytest.mark.parametrize("lam", [0.2, 0.9, 1.7, 3.5])
@pytest.mark.parametrize("mu", [0.3, 1.1, 2.6])
@pytest.mark.parametrize("rho", [-0.2, 0.0, 0.1])
def test_score_matrix_invariants(lam: float, mu: float, rho: float) -> None:
    rho, _ = dc.feasible_rho(rho, lam, mu)
    matrix = dc.score_matrix(lam, mu, rho)
    probs = matrix.probabilities
    assert bool(np.all(probs >= 0.0))
    assert math.fsum(probs.ravel().tolist()) == pytest.approx(1.0, abs=1e-12)
    assert dc.MIN_GRID_GOALS <= matrix.max_goals <= dc.MAX_GRID_GOALS
    assert matrix.tail_mass <= dc.DEFAULT_TAIL_TOLERANCE
    assert QualityFlag.SCORE_TAIL_TRUNCATED not in matrix.flags
    # τ preserva a massa: fora do bloco 2×2 a matriz é a mesma com e sem ρ.
    independent = dc.score_matrix(lam, mu, 0.0, max_goals=matrix.max_goals).probabilities
    outside = np.ones_like(probs, dtype=bool)
    outside[:2, :2] = False
    assert np.allclose(probs[outside], independent[outside], rtol=1e-12, atol=0.0)
    assert math.fsum(probs[:2, :2].ravel().tolist()) == pytest.approx(
        math.fsum(independent[:2, :2].ravel().tolist()), abs=1e-12
    )


def test_independent_matrix_is_the_poisson_product() -> None:
    matrix = dc.score_matrix(1.3, 0.8, 0.0, max_goals=25)
    px, py = dc.poisson_pmf(1.3, 25), dc.poisson_pmf(0.8, 25)
    assert matrix.probabilities[2, 1] == pytest.approx(px[2] * py[1], rel=1e-12)
    assert px[3] == pytest.approx(math.exp(-1.3) * 1.3**3 / 6, rel=1e-15)


def test_score_matrix_errors_and_tail_flag() -> None:
    with pytest.raises(ModelFitError, match="τ"):
        dc.score_matrix(2.0, 2.0, -0.6)
    with pytest.raises(ModelFitError):
        dc.score_matrix(0.0, 1.0, 0.0)
    with pytest.raises(ModelFitError):
        dc.score_matrix(1.0, 1.0, math.nan)
    with pytest.raises(ValueError, match="max_goals"):
        dc.score_matrix(1.0, 1.0, 0.0, max_goals=31)
    with pytest.raises(ValueError, match="tail_tolerance"):
        dc.score_matrix(1.0, 1.0, 0.0, tail_tolerance=0.0)
    short = dc.score_matrix(2.5, 2.0, 0.0, max_goals=3)
    assert QualityFlag.SCORE_TAIL_TRUNCATED in short.flags
    assert math.fsum(short.probabilities.ravel().tolist()) == pytest.approx(1.0, abs=1e-12)


# --------------------------------------------------------------------------- mercados


MATRIX = dc.score_matrix(1.7, 1.1, -0.1)


@pytest.mark.parametrize(
    ("kind", "line"),
    [
        *((MarketKind.OVER_UNDER, x) for x in (0.5, 1.75, 2.0, 2.25, 2.5, 3.0, 3.75)),
        *(
            (MarketKind.ASIAN_HANDICAP, x)
            for x in (-1.75, -1.0, -0.75, -0.25, 0.0, 0.25, 0.5, 1.25)
        ),
    ],
)
def test_market_probabilities_agree_with_settlement(kind: MarketKind, line: float) -> None:
    key = MarketKey(kind=kind, line=line)
    derived = dc.market_probabilities(MATRIX, key)
    for selection in (0, 1):
        ref = outcome_probabilities(MATRIX.probabilities, key, selection)
        got = derived.selections[selection]
        for a, b in (
            (ref.win, got.win),
            (ref.half_win, got.half_win),
            (ref.void, got.void),
            (ref.half_loss, got.half_loss),
            (ref.loss, got.loss),
        ):
            assert a == pytest.approx(b, abs=1e-14)
        assert got.win + got.half_win + got.void + got.half_loss + got.loss == pytest.approx(1.0)
    q = outcome_probabilities(MATRIX.probabilities, key, 0).no_vig_probability()
    assert derived.probabilities[0] == pytest.approx(q, abs=1e-14)
    assert math.fsum(derived.probabilities) == pytest.approx(1.0, abs=1e-15)


def test_one_x_two_and_draw_no_bet() -> None:
    home, draw, away = dc.market_probabilities(MATRIX, ONE_X_TWO).probabilities
    assert home + draw + away == pytest.approx(1.0, abs=1e-15)
    assert float(np.trace(MATRIX.probabilities)) == pytest.approx(draw, abs=1e-15)
    dnb = dc.market_probabilities(MATRIX, dc.DNB_MARKET)
    assert dnb.probabilities[0] == pytest.approx(home / (home + away), abs=1e-14)
    assert dnb.selections[0].void == pytest.approx(draw, abs=1e-15)


def test_over_under_is_monotone_in_the_line() -> None:
    overs = [
        dc.market_probabilities(
            MATRIX, MarketKey(kind=MarketKind.OVER_UNDER, line=x)
        ).probabilities[0]
        for x in (0.5, 1.5, 2.5, 3.5, 4.5)
    ]
    assert overs == sorted(overs, reverse=True)


def test_predicted_match_probabilities_are_open(league: League) -> None:
    model = fit(league).fit
    pred = dc.predict_match(
        model,
        "t00",
        "t19",
        kickoff_utc=league.end + timedelta(days=2),
        t_decision_utc=league.end,
    )
    for key in (ONE_X_TWO, MarketKey(kind=MarketKind.ASIAN_HANDICAP, line=-0.75)):
        probs = dc.market_probabilities(pred.matrix, key).probabilities
        assert all(0.0 < p < 1.0 for p in probs)


def test_context_multipliers_scale_the_rates(league: League) -> None:
    model = fit(league).fit
    kickoff = league.end + timedelta(days=2)
    plain = dc.predict_match(model, "t00", "t01", kickoff_utc=kickoff, t_decision_utc=league.end)
    assert plain.base_lambdas == (plain.lambda_home, plain.lambda_away)
    tired = dc.predict_match(
        model,
        "t00",
        "t01",
        kickoff_utc=kickoff,
        t_decision_utc=league.end,
        lambda_multipliers=(0.9, 1.05),
    )
    assert tired.base_lambdas == plain.base_lambdas
    assert tired.lambda_home == plain.lambda_home * 0.9
    assert tired.lambda_away == plain.lambda_away * 1.05
    assert tired.matrix.rho == plain.matrix.rho or QualityFlag.RHO_CLAMPED in tired.flags


@pytest.mark.parametrize("factor", [0.0, -1.0, math.nan, math.inf, True])
def test_context_multipliers_must_be_positive(league: League, factor: float) -> None:
    model = fit(league).fit
    kickoff = league.end + timedelta(days=2)
    with pytest.raises(ValueError, match="multiplicador"):
        dc.predict_match(
            model,
            "t00",
            "t01",
            kickoff_utc=kickoff,
            t_decision_utc=league.end,
            lambda_multipliers=(1.0, factor),
        )
