from __future__ import annotations

import math
from decimal import Decimal, localcontext
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray
from scipy import optimize as scipy_optimize

from evquant.core_contracts.errors import DevigNumericalError, InvalidOddsError
from evquant.core_contracts.quality import QualityFlag
from evquant.modeling_calibration.devig import (
    DevigMethod,
    DevigResult,
    devig,
    devig_multiplicative,
    devig_power,
    devig_shin,
    shin_probabilities,
)

SEED = 20_261_210
F64 = NDArray[np.float64]


# ----------------------------------------------------------------- oráculos independentes


def shin_forward(p_true: F64, z: float) -> F64:
    """Modelo de Shin direto: π_i = β·√(z p_i + (1 − z) p_i²), β = Σ √(·). Devolve odds."""
    s = np.sqrt(z * p_true + (1.0 - z) * p_true**2)
    out: F64 = 1.0 / (s.sum() * s)
    return out


def shin_z_decimal_bisection(odds: F64) -> float:
    """Oráculo independente: bisseção em Decimal (50 dígitos) sobre a forma original
    p_i(z) = (√(z² + 4(1 − z)π_i²/B) − z) / (2(1 − z)), sem a racionalização do módulo.

    (A iteração de ponto fixo de Jullien & Salanié não serve de oráculo para n = 3:
    |g'(0)| = √B > 1, logo não é contração perto de z = 0.)
    """
    with localcontext() as ctx:
        ctx.prec = 50
        pi = [Decimal(1) / Decimal(float(o)) for o in odds]
        booksum = sum(pi, Decimal(0))

        def excess(z: Decimal) -> Decimal:
            total = Decimal(0)
            for p in pi:
                total += ((z * z + 4 * (1 - z) * p * p / booksum).sqrt() - z) / (2 * (1 - z))
            return total - 1

        lo, hi = Decimal(0), Decimal(1) - Decimal("1e-30")
        assert excess(lo) > 0 > excess(hi)
        for _ in range(140):
            mid = (lo + hi) / 2
            if excess(mid) > 0:
                lo = mid
            else:
                hi = mid
        return float((lo + hi) / 2)


def shin_closed_form_two_way(odds: F64) -> tuple[float, F64]:
    """n = 2: z = (B − 1)(B − d²) / (B(1 − d²)), p = ((1 + d)/2, (1 − d)/2), d = π1 − π2."""
    pi = 1.0 / odds
    booksum = float(pi.sum())
    d = float(pi[0] - pi[1])
    z = (booksum - 1.0) * (booksum - d * d) / (booksum * (1.0 - d * d))
    return z, np.array([(1.0 + d) / 2.0, (1.0 - d) / 2.0])


def assert_valid(res: DevigResult) -> None:
    p = res.probabilities
    assert p.ndim == 1
    assert np.all(np.isfinite(p))
    assert np.all((p > 0.0) & (p < 1.0))
    assert abs(float(p.sum()) - 1.0) <= 1e-12


def random_margin_markets(rng: np.random.Generator, n_markets: int, n_out: int) -> list[F64]:
    """Mercados com margem multiplicativa 1–12 % sobre probabilidades Dirichlet."""
    markets: list[F64] = []
    while len(markets) < n_markets:
        p = rng.dirichlet(np.full(n_out, 2.0))
        p = np.clip(p, 0.01, None)
        p = p / p.sum()
        margin = rng.uniform(0.01, 0.12)
        implied = p * (1.0 + margin)
        if float(implied.max()) < 0.97:  # rejeita mercados com odd <= ~1.03
            markets.append(1.0 / implied)
    return markets


# ------------------------------------------------------------------------------- Shin


def test_shin_round_trip_recovers_true_probabilities_and_z() -> None:
    rng = np.random.default_rng(SEED)
    for _ in range(300):
        p_true = rng.dirichlet([3.0, 2.0, 2.5])
        p_true = np.clip(p_true, 0.02, None)
        p_true /= p_true.sum()
        z_true = float(rng.uniform(0.002, 0.10))
        res = devig_shin(shin_forward(p_true, z_true))
        assert_valid(res)
        assert res.method_used is DevigMethod.SHIN
        assert res.flags == frozenset()
        assert res.parameter is not None
        assert res.parameter == pytest.approx(z_true, abs=1e-10)
        np.testing.assert_allclose(res.probabilities, p_true, atol=1e-10)


@pytest.mark.parametrize("n_out", [3, 4, 6])
def test_shin_matches_decimal_oracle(n_out: int) -> None:
    rng = np.random.default_rng(SEED + n_out)
    for odds in random_margin_markets(rng, 100, n_out):
        res = devig_shin(odds)
        assert_valid(res)
        assert res.parameter is not None
        assert 0.0 <= res.parameter < 1.0
        assert res.parameter == pytest.approx(shin_z_decimal_bisection(odds), abs=1e-10)


def test_shin_two_way_matches_closed_form() -> None:
    rng = np.random.default_rng(SEED)
    for odds in random_margin_markets(rng, 200, 2):
        z_cf, p_cf = shin_closed_form_two_way(odds)
        res = devig_shin(odds)
        assert_valid(res)
        assert res.parameter == pytest.approx(z_cf, abs=1e-12)
        np.testing.assert_allclose(res.probabilities, p_cf, atol=1e-12)


def test_shin_known_1x2_example() -> None:
    odds = np.array([2.10, 3.40, 3.60])
    res = devig_shin(odds)
    assert_valid(res)
    assert res.overround == pytest.approx(1 / 2.10 + 1 / 3.40 + 1 / 3.60 - 1.0)
    # p_i(z) do próprio modelo com o z devolvido tem de somar 1 (resíduo do solver).
    assert res.parameter is not None
    assert float(shin_probabilities(res.parameter, odds).sum()) == pytest.approx(1.0, abs=1e-12)


def test_shin_favourite_longshot_shift_vs_multiplicative() -> None:
    """Para z > 0, p_i/π_i é crescente em π_i: o favorito sobe e o outsider desce."""
    rng = np.random.default_rng(SEED)
    for odds in random_margin_markets(rng, 200, 3):
        pi = 1.0 / odds
        mult = devig_multiplicative(odds).probabilities
        shin = devig_shin(odds).probabilities
        fav, longshot = int(np.argmax(pi)), int(np.argmin(pi))
        assert shin[fav] > mult[fav]
        assert shin[longshot] < mult[longshot]


def test_shin_z_grows_with_margin_for_fixed_shape() -> None:
    base = np.array([0.5, 0.3, 0.2])
    zs = []
    for margin in (0.02, 0.05, 0.08, 0.12):
        res = devig_shin(1.0 / (base * (1.0 + margin)))
        assert res.parameter is not None
        zs.append(res.parameter)
    assert zs == sorted(zs)
    assert len(set(zs)) == len(zs)


def test_shin_zero_margin_is_multiplicative_with_flags() -> None:
    res = devig_shin([2.0, 4.0, 4.0])  # B = 1 exatamente
    assert res.method_used is DevigMethod.MULTIPLICATIVE
    assert res.parameter is None
    assert res.flags == {
        QualityFlag.NON_POSITIVE_MARGIN,
        QualityFlag.DEVIG_FALLBACK_MULTIPLICATIVE,
    }
    np.testing.assert_array_equal(res.probabilities, [0.5, 0.25, 0.25])


def test_shin_underround_falls_back_with_flag() -> None:
    res = devig_shin([2.10, 3.90, 4.20])  # B < 1 (best-price compósito)
    assert res.booksum < 1.0
    assert res.used_fallback
    assert QualityFlag.NON_POSITIVE_MARGIN in res.flags
    assert_valid(res)


# ------------------------------------------------------------------------------ Power


def test_power_round_trip_binary() -> None:
    rng = np.random.default_rng(SEED)
    for _ in range(300):
        p1 = float(rng.uniform(0.03, 0.97))
        p_true = np.array([p1, 1.0 - p1])
        k_true = float(rng.uniform(1.005, 1.25))
        odds = 1.0 / p_true ** (1.0 / k_true)
        res = devig_power(odds)
        assert_valid(res)
        assert res.method_used is DevigMethod.POWER
        assert res.parameter == pytest.approx(k_true, rel=1e-9)
        np.testing.assert_allclose(res.probabilities, p_true, atol=1e-10)


def test_power_residual_and_k_regimes() -> None:
    over = devig_power([1.90, 1.95])  # B > 1  -> k > 1
    under = devig_power([2.05, 2.10])  # B < 1  -> k < 1
    fair = devig_power([2.0, 2.0])  # B = 1  -> k = 1
    for res in (over, under, fair):
        assert_valid(res)
        assert res.parameter is not None
    assert over.parameter is not None
    assert over.parameter > 1.0
    assert over.flags == frozenset()
    assert under.parameter is not None
    assert under.parameter < 1.0
    assert under.flags == {QualityFlag.NON_POSITIVE_MARGIN}
    assert under.method_used is DevigMethod.POWER
    assert fair.parameter == pytest.approx(1.0, abs=1e-12)


def test_power_parameter_solves_equation() -> None:
    odds = np.array([1.62, 2.45])
    res = devig_power(odds)
    assert res.parameter is not None
    assert float(np.sum((1.0 / odds) ** res.parameter)) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize(
    "odds",
    [[1.001, 500.0], [1.0000001, 1e300], [1.0 + 2**-52, 3.0], [700.0, 1.002], [1.5, 1.5]],
)
def test_power_extreme_but_valid_odds_converge(odds: list[float]) -> None:
    res = devig_power(odds)
    assert_valid(res)
    assert res.method_used is DevigMethod.POWER


# ------------------------------------------------------------------ invariantes comuns


@pytest.mark.parametrize("method", [DevigMethod.SHIN, DevigMethod.POWER])
def test_order_preserved_and_sum_one_on_random_markets(method: DevigMethod) -> None:
    rng = np.random.default_rng(SEED)
    n_out = 3 if method is DevigMethod.SHIN else 2
    for odds in random_margin_markets(rng, 300, n_out):
        res = devig(odds, method)
        assert_valid(res)
        assert res.method_used is method
        np.testing.assert_array_equal(np.argsort(res.probabilities), np.argsort(1.0 / odds))


def test_determinism_no_mutation_and_read_only_output() -> None:
    odds = np.array([2.10, 3.40, 3.60])
    snapshot = odds.copy()
    a, b = devig_shin(odds), devig_shin(odds)
    np.testing.assert_array_equal(a.probabilities, b.probabilities)
    assert a.parameter == b.parameter
    np.testing.assert_array_equal(odds, snapshot)
    with pytest.raises(ValueError, match="read-only"):
        a.probabilities[0] = 0.0


def test_default_dispatch() -> None:
    assert devig([1.9, 1.95]).method_used is DevigMethod.POWER
    assert devig([2.1, 3.4, 3.6]).method_used is DevigMethod.SHIN
    assert devig([2.1, 3.4, 3.6], DevigMethod.MULTIPLICATIVE).method_used is (
        DevigMethod.MULTIPLICATIVE
    )


def test_multiplicative_basic() -> None:
    res = devig_multiplicative([1.8, 2.0])
    pi = np.array([1 / 1.8, 1 / 2.0])
    np.testing.assert_allclose(res.probabilities, pi / pi.sum(), rtol=1e-15)
    assert not res.used_fallback
    assert res.flags == frozenset()


# ------------------------------------------------------------- falhas e fallback


@pytest.mark.parametrize(
    "bad",
    [
        [],
        [2.0],
        [1.0, 2.0],
        [0.5, 3.0],
        [math.nan, 2.0],
        [math.inf, 2.0],
        [-math.inf, 2.0],
        [[2.0, 2.0], [2.0, 2.0]],
        ["a", "b"],
    ],
)
@pytest.mark.parametrize("fn", [devig_shin, devig_power, devig_multiplicative, devig])
def test_invalid_odds_fail_closed(bad: object, fn: Any) -> None:
    with pytest.raises(InvalidOddsError):
        fn(bad)


def _raising_brentq(*_args: object, **_kwargs: object) -> tuple[float, object]:
    raise RuntimeError("solver indisponível")


class _NotConverged:
    converged = False
    iterations = 200


def _not_converged_brentq(*_args: object, **_kwargs: object) -> tuple[float, object]:
    return 0.5, _NotConverged()


def _nan_root_brentq(*_args: object, **_kwargs: object) -> tuple[float, object]:
    class _Ok:
        converged = True
        iterations = 3

    return math.nan, _Ok()


@pytest.mark.parametrize("fake", [_raising_brentq, _not_converged_brentq, _nan_root_brentq])
@pytest.mark.parametrize(
    ("fn", "odds"), [(devig_shin, [2.1, 3.4, 3.6]), (devig_power, [1.9, 1.95])]
)
def test_solver_failure_falls_back_deterministically(
    monkeypatch: pytest.MonkeyPatch, fake: Any, fn: Any, odds: list[float]
) -> None:
    monkeypatch.setattr(scipy_optimize, "brentq", fake)
    res = fn(odds)
    assert_valid(res)
    assert res.method_used is DevigMethod.MULTIPLICATIVE
    assert res.parameter is None
    assert {QualityFlag.DEVIG_SOLVER_FAILED, QualityFlag.DEVIG_FALLBACK_MULTIPLICATIVE} <= res.flags
    np.testing.assert_array_equal(res.probabilities, devig_multiplicative(odds).probabilities)


def test_degenerate_after_fallback_raises() -> None:
    # π = (≈1, 1e-300): B < 1 -> multiplicativo -> p0 arredonda para 1.0 -> fail-closed.
    with pytest.raises(DevigNumericalError):
        devig_shin([1.0000001, 1e300])
    with pytest.raises(DevigNumericalError):
        devig_multiplicative([1.0000001, 1e300])


def test_degenerate_power_after_solver_failure_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(scipy_optimize, "brentq", _raising_brentq)
    with pytest.raises(DevigNumericalError):
        devig_power([1.0000001, 1e300])


@pytest.mark.parametrize("z", [-0.1, 1.1, math.nan])
def test_shin_probabilities_rejects_bad_z(z: float) -> None:
    with pytest.raises(ValueError, match="z tem de estar"):
        shin_probabilities(z, [2.0, 2.0])
