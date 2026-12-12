"""Configuração do orquestrador, ``.env`` e segredos (nunca expostos em repr)."""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from evquant.core_contracts.errors import ConfigurationError
from evquant.orchestration.settings import (
    Secrets,
    load_orchestrator_settings,
    load_orchestrator_settings_yaml,
    merged_environ,
    parse_env_file,
    season_start_year,
)

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "config" / "orchestrator.example.yaml"
INGESTION = {
    "sources": [
        {
            "source_id": "the_odds_api",
            "priority": 1,
            "bucket": {"capacity": 2, "refill_per_second": 0.5},
            "quota": {"limit": 500, "period": "month", "reserve_high_priority": 60},
        },
        {
            "source_id": "football_data",
            "priority": 0,
            "bucket": {"capacity": 1, "refill_per_second": 0.2},
            "quota": {"limit": 200, "period": "day"},
        },
    ]
}


def data(**over: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "leagues": [
            {
                "competition_id": "eng.premier_league",
                "the_odds_api": "soccer_epl",
                "football_data": "E0",
            }
        ],
        "ingestion": INGESTION,
    }
    out.update(over)
    return out


def test_example_file_is_valid_and_costs_one_credit_per_snapshot() -> None:
    settings = load_orchestrator_settings_yaml(EXAMPLE.read_text(encoding="utf-8"))
    assert len(settings.leagues) == 8
    assert settings.the_odds_api.books()[0] == "pinnacle"
    assert len(settings.the_odds_api.books()) == 10
    assert settings.the_odds_api.snapshot_cost() == 1
    assert settings.ingestion.source("the_odds_api").quota.limit == 500
    assert settings.ingestion.source("api_football").quota.limit == 100
    assert settings.api_football.enabled is False
    assert settings.the_odds_api.policy().horizon == timedelta(hours=36)


def test_defaults_and_costs() -> None:
    settings = load_orchestrator_settings(data())
    assert settings.cycle_interval == timedelta(minutes=15)
    eleven = load_orchestrator_settings(
        data(
            the_odds_api={
                "target_books": [f"b{i}" for i in range(10)],
                "markets": ["h2h", "totals"],
            }
        )
    )
    assert eleven.the_odds_api.snapshot_cost() == 4  # 2 mercados × 2 regiões (11 casas)


@pytest.mark.parametrize(
    "over",
    [
        {"leagues": []},
        {"leagues": [{"competition_id": "x.y"}]},
        {"leagues": [{"competition_id": "x.y", "football_data": "E9"}]},
        {
            "leagues": [
                {"competition_id": "a.b", "the_odds_api": "soccer_epl"},
                {"competition_id": "c.d", "the_odds_api": "soccer_epl"},
            ]
        },
        {"leagues": [{"competition_id": "a.b", "api_football": 39}]},  # sem fonte em ingestion
        {"the_odds_api": {"sharp_book": "pinnacle", "target_books": ["pinnacle"]}},
        {"the_odds_api": {"markets": []}},
        {"the_odds_api": {"bands": [{"name": "a", "max_tau": "PT2H", "min_interval": "PT0S"}]}},
        {"unknown": 1},
    ],
)
def test_invalid_settings(over: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        load_orchestrator_settings(data(**over))


def test_yaml_root_must_be_mapping() -> None:
    with pytest.raises(ConfigurationError):
        load_orchestrator_settings_yaml("- 1\n")


def test_season_boundary_in_july() -> None:
    assert season_start_year(date(2026, 12, 12)) == 2026
    assert season_start_year(date(2027, 6, 30)) == 2026
    assert season_start_year(date(2027, 7, 1)) == 2027


def test_env_file_parsing() -> None:
    text = (
        "# comentário\n\nTHE_ODDS_API_KEY=abc123\nexport API_FOOTBALL_KEY='q 1'\n"
        'X="y" \nZ=v # nota\nEMPTY=\n'
    )
    assert parse_env_file(text) == {
        "THE_ODDS_API_KEY": "abc123",
        "API_FOOTBALL_KEY": "q 1",
        "X": "y",
        "Z": "v",
        "EMPTY": "",
    }
    with pytest.raises(ConfigurationError, match="linha 2"):
        parse_env_file("A=1\nnão é atribuição\n")


def test_secrets_from_merged_environ_never_leak() -> None:
    env = merged_environ({"THE_ODDS_API_KEY": "from-process"}, "THE_ODDS_API_KEY=from-file\n")
    secrets = Secrets.from_environ(env)
    assert secrets.the_odds_api_key == "from-process"
    assert secrets.api_football_key is None
    assert "from-process" not in repr(secrets)
    assert "from-process" not in str(secrets)
    assert repr(secrets) == "Secrets(the_odds_api_key=***, api_football_key=None)"
    assert Secrets.from_environ({"THE_ODDS_API_KEY": "  "}).the_odds_api_key is None
    with pytest.raises(ConfigurationError, match="espaços ou aspas"):
        Secrets.from_environ({"API_FOOTBALL_KEY": "a b"})
    assert merged_environ({}, None) == {}
