from __future__ import annotations

import math

import numpy as np
import pytest

from evquant.core_contracts.errors import InvalidOddsError, InvalidProbabilityError
from evquant.core_contracts.numeric import (
    as_decimal_odds,
    as_open_probabilities,
    logarithmic_pool,
)


def test_odds_returns_copy_not_alias() -> None:
    src = np.array([2.0, 3.5])
    out = as_decimal_odds(src)
    out[0] = 99.0
    assert src[0] == 2.0


def test_scalar_becomes_vector() -> None:
    assert as_decimal_odds(1.5).shape == (1,)
    assert as_open_probabilities(0.3).shape == (1,)


@pytest.mark.parametrize(
    "bad",
    [[], [1.0], [0.5], [-2.0], [math.nan], [math.inf], [-math.inf], [[2.0, 2.0]], ["x"]],
)
def test_invalid_odds_fail_closed(bad: object) -> None:
    with pytest.raises(InvalidOddsError):
        as_decimal_odds(bad)  # type: ignore[arg-type]


def test_min_size_enforced() -> None:
    with pytest.raises(InvalidOddsError):
        as_decimal_odds([2.0], min_size=2)


@pytest.mark.parametrize(
    "bad", [[], [0.0], [1.0], [-0.1], [1.1], [math.nan], [math.inf], [[0.5]], ["x"]]
)
def test_invalid_probabilities_fail_closed(bad: object) -> None:
    with pytest.raises(InvalidProbabilityError):
        as_open_probabilities(bad)  # type: ignore[arg-type]


# --------------------------------------------------------------------------- pool logarítmico


@pytest.mark.parametrize("weight", [0.0, 0.1, 0.5, 0.9, 1.0])
def test_logarithmic_pool_formula_and_bounds(weight: float) -> None:
    a, b = (0.5, 0.3, 0.2), (0.4, 0.35, 0.25)
    pooled = logarithmic_pool(a, b, weight)
    raw = [x**weight * y ** (1 - weight) for x, y in zip(a, b, strict=True)]
    assert pooled == pytest.approx(tuple(v / sum(raw) for v in raw), abs=1e-15)
    assert math.fsum(pooled) == pytest.approx(1.0, abs=1e-15)
    if weight == 0.0:
        assert pooled == b  # exatamente o mercado
    if weight == 1.0:
        assert pooled == a


def test_logarithmic_pool_two_way_is_a_logit_average() -> None:
    pooled = logarithmic_pool((0.7, 0.3), (0.55, 0.45), 0.3)
    logit = 0.3 * math.log(0.7 / 0.3) + 0.7 * math.log(0.55 / 0.45)
    assert pooled[0] == pytest.approx(1 / (1 + math.exp(-logit)), abs=1e-15)


@pytest.mark.parametrize(
    ("a", "b", "w"),
    [
        ((0.5, 0.5), (0.2, 0.3, 0.5), 0.5),
        ((1.0, 0.0), (0.5, 0.5), 0.5),
        ((0.5,), (0.5,), 0.5),
        ((0.5, 0.5), (0.5, 0.5), 1.5),
        ((0.5, 0.5), (0.5, 0.5), math.nan),
        ((0.5, 0.5), (0.5, 0.5), True),
        ((0.5, 0.5), (0.5, 0.5), "0.5"),
    ],
)
def test_logarithmic_pool_rejects_invalid_inputs(a: object, b: object, w: object) -> None:
    with pytest.raises(InvalidProbabilityError):
        logarithmic_pool(a, b, w)  # type: ignore[arg-type]
