"""Configuração de ingestão: YAML de exemplo, validação estrita e acessores."""

from __future__ import annotations

from datetime import timedelta
from pathlib import Path

import pytest
from pydantic import ValidationError

from evquant.core_contracts.errors import ConfigurationError
from evquant.ingestion_cache.config import (
    load_ingestion_settings,
    load_ingestion_settings_yaml,
)
from evquant.ingestion_cache.quota import QuotaPeriod

EXAMPLE = Path(__file__).resolve().parents[2] / "config" / "ingestion.example.yaml"


def minimal(**over: object) -> dict[str, object]:
    source: dict[str, object] = {
        "source_id": "s",
        "priority": 0,
        "bucket": {"capacity": 1, "refill_per_second": 1.0},
        "quota": {"limit": 10, "period": "day"},
    }
    source.update(over)
    return {"sources": [source]}


def test_example_file_loads() -> None:
    settings = load_ingestion_settings_yaml(EXAMPLE.read_text(encoding="utf-8"))
    assert set(settings.priorities()) == {
        "oddspapi",
        "the_odds_api",
        "football_data",
        "api_football",
    }
    assert settings.quotas()["the_odds_api"].limit == 500
    assert settings.priorities()["oddspapi"] > settings.priorities()["football_data"]
    assert settings.quotas()["oddspapi"].period is QuotaPeriod.MONTH
    assert settings.buckets()["oddspapi"].capacity == 1
    assert settings.ttl.lineup_window == timedelta(minutes=75)
    assert settings.source("the_odds_api").breaker.failure_threshold == 3


def test_minimal_mapping() -> None:
    settings = load_ingestion_settings(minimal())
    assert settings.timeout_s == 20.0
    assert settings.breakers()["s"].half_open_max_probes == 1


@pytest.mark.parametrize(
    "data",
    [
        minimal(unexpected=1),
        minimal(source_id="Bad-Id"),
        minimal(priority=-1),
        minimal(bucket={"capacity": 0, "refill_per_second": 1}),
        minimal(quota={"limit": 10, "period": "week"}),
        minimal(quota={"limit": 10, "period": "day", "reserve_high_priority": 10}),
        {"sources": [], "timeout_s": 0},
    ],
)
def test_invalid_settings(data: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        load_ingestion_settings(data)


def test_duplicate_sources_rejected() -> None:
    data = minimal()
    sources = data["sources"]
    assert isinstance(sources, list)
    with pytest.raises(ValidationError, match="repetido"):
        load_ingestion_settings({"sources": [sources[0], sources[0]]})


def test_unknown_source_lookup() -> None:
    with pytest.raises(ConfigurationError, match="não configurada"):
        load_ingestion_settings(minimal()).source("x")


def test_yaml_root_must_be_mapping() -> None:
    with pytest.raises(ConfigurationError, match="mapeamento"):
        load_ingestion_settings_yaml("- a\n- b\n")
