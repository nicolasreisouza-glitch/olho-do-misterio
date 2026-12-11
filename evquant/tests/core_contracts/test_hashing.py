"""Testes do JSON canónico e dos hashes de configuração/conteúdo."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from enum import Enum

import numpy as np
import pytest

from evquant.core_contracts.errors import NaiveDatetimeError
from evquant.core_contracts.hashing import canonical_json, config_hash, content_sha256
from evquant.core_contracts.schemas import MarketKey, MarketKind


class Colour(Enum):
    RED = "red"


@dataclass(frozen=True)
class Params:
    alpha: float
    caps: tuple[float, ...]


def test_dict_order_does_not_matter() -> None:
    assert config_hash({"a": 1, "b": [1, 2]}) == config_hash({"b": [1, 2], "a": 1})


def test_canonical_text_is_compact_sorted_utf8() -> None:
    assert (
        canonical_json({"b": "ç", "a": [1, 2.5, None, True]}) == '{"a":[1,2.5,null,true],"b":"ç"}'
    )


def test_unicode_forms_are_unified() -> None:
    composed = "Atlético"
    decomposed = "Atle\u0301tico"
    assert composed != decomposed
    assert config_hash({"team": composed}) == config_hash({"team": decomposed})


def test_types_are_significant() -> None:
    assert config_hash({"x": 1}) != config_hash({"x": 1.0})
    assert config_hash({"x": True}) != config_hash({"x": 1})


def test_negative_zero_equals_zero() -> None:
    assert canonical_json(-0.0) == canonical_json(0.0)


@pytest.mark.parametrize("bad", [math.nan, math.inf, -math.inf])
def test_non_finite_rejected(bad: float) -> None:
    with pytest.raises(ValueError, match="não finito"):
        config_hash({"x": bad})


def test_sets_are_ordered_deterministically() -> None:
    assert canonical_json({3, 1, 2}) == "[1,2,3]"
    assert canonical_json(frozenset({"b", "a"})) == '["a","b"]'


def test_supported_rich_types() -> None:
    payload = {
        "enum": Colour.RED,
        "np_int": np.int64(7),
        "np_float": np.float64(0.25),
        "array": np.array([1.5, 2.0]),
        "when": datetime(2026, 1, 2, 3, 4, 5, tzinfo=UTC),
        "day": date(2026, 1, 2),
        "span": timedelta(seconds=1),
        "dc": Params(alpha=0.25, caps=(0.02, 0.03)),
        "model": MarketKey(kind=MarketKind.OVER_UNDER, line=2.5),
    }
    assert canonical_json(payload) == (
        '{"array":[1.5,2.0],"day":"2026-01-02","dc":{"alpha":0.25,"caps":[0.02,0.03]},'
        '"enum":"red","model":{"kind":"OU","line":2.5},"np_float":0.25,"np_int":7,'
        '"span":1000000,"when":"2026-01-02T03:04:05.000000Z"}'
    )


def test_naive_datetime_rejected() -> None:
    with pytest.raises(NaiveDatetimeError):
        config_hash({"t": datetime(2026, 1, 1)})


def test_unsupported_type_rejected() -> None:
    with pytest.raises(TypeError, match="sem forma canónica"):
        config_hash({"x": object()})


def test_non_string_keys_rejected() -> None:
    with pytest.raises(TypeError, match="chaves"):
        config_hash({1: "a"})


def test_nfc_key_collision_rejected() -> None:
    with pytest.raises(ValueError, match="colidem"):
        config_hash({"é": 1, "e\u0301": 2})


def test_known_vector() -> None:
    assert config_hash({}) == "sha256:" + hashlib.sha256(b"{}").hexdigest()
    assert config_hash({"alpha": 0.25}).startswith("sha256:")
    assert len(config_hash({"alpha": 0.25})) == len("sha256:") + 64


def test_content_sha256() -> None:
    assert content_sha256(b"abc") == hashlib.sha256(b"abc").hexdigest()
    assert content_sha256(bytearray(b"abc")) == content_sha256(memoryview(b"abc"))
    with pytest.raises(TypeError):
        content_sha256("abc")  # type: ignore[arg-type]
