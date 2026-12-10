from __future__ import annotations

import math

import numpy as np
import pytest

from evquant.core_contracts.errors import InvalidOddsError, InvalidProbabilityError
from evquant.core_contracts.numeric import as_decimal_odds, as_open_probabilities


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
