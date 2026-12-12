"""Aliases do orquestrador: completar a tabela, ids provisórios exatos e sugestões a rever."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from evquant.core_contracts.errors import ConfigurationError
from evquant.core_contracts.schemas import SourceFixtureRecord
from evquant.normalization_alignment.canonical_ids import AliasConfig, AliasTable, EntityKind
from evquant.orchestration.aliases import (
    apply_suggestions,
    augment_aliases,
    config_needs,
    load_alias_config,
    missing_aliases_yaml,
    missing_team_aliases,
    slug,
)

KICKOFF = datetime(2026, 12, 12, 15, 0, tzinfo=UTC)
CONFIG = AliasConfig(
    version="t1",
    competitions={"eng.premier_league": {"football_data": ["E0"]}},
    teams={
        "eng.arsenal": {"football_data": ["Arsenal"]},
        "eng.manchester_city": {"football_data": ["Man City"]},
        "eng.brighton_hove_albion": {"football_data": ["Brighton"]},
        "eng.chelsea": {"football_data": ["Chelsea"], "the_odds_api": ["Chelsea"]},
        "esp.chelsea": {"football_data": ["Chelsea B"]},
    },
    books={"pinnacle": {"football_data": ["pinnacle"]}},
)
NEEDS = config_needs(
    [("eng.premier_league", "soccer_epl", "E0", 39)],
    odds_books=("pinnacle", "betclic_fr"),
    football_data_books=("pinnacle",),
)


def fixture(home: str, away: str) -> SourceFixtureRecord:
    return SourceFixtureRecord(
        source="the_odds_api",
        source_event_id=f"{slug(home)}-{slug(away)}",
        competition_alias="soccer_epl",
        home_alias=home,
        away_alias=away,
        kickoff_utc=KICKOFF,
    )


def test_slug_is_ascii_and_rejects_empty() -> None:
    assert slug("Bayern München") == "bayern_munchen"
    assert slug("  Brighton & Hove Albion ") == "brighton_hove_albion"
    with pytest.raises(ConfigurationError):
        slug("—")


def test_config_needs_are_added_and_conflicts_refused() -> None:
    augmented = augment_aliases(CONFIG, NEEDS, (), provisional_teams=False)
    table = augmented.table
    assert table.resolve(EntityKind.COMPETITION, "the_odds_api", "soccer_epl") == (
        "eng.premier_league"
    )
    assert table.resolve(EntityKind.COMPETITION, "api_football", "39") == "eng.premier_league"
    assert table.resolve(EntityKind.BOOK, "the_odds_api", "betclic_fr") == "betclic_fr"
    assert augmented.provisional == {}
    assert table.version == "t1"
    clash = config_needs([("esp.la_liga", None, "E0", None)], odds_books=(), football_data_books=())
    with pytest.raises(ConfigurationError, match="já aponta"):
        augment_aliases(CONFIG, clash, (), provisional_teams=False)


def test_unknown_teams_get_exact_provisional_ids() -> None:
    fixtures = [
        fixture("Arsenal", "Chelsea"),
        fixture("Manchester City", "Brighton and Hove Albion"),
        fixture("ARSENAL", "Manchester City"),  # o mesmo nome normalizado: um só id
    ]
    augmented = augment_aliases(CONFIG, NEEDS, fixtures, provisional_teams=True)
    assert augmented.provisional == {
        "Arsenal": "toa.arsenal",
        "Brighton and Hove Albion": "toa.brighton_and_hove_albion",
        "Manchester City": "toa.manchester_city",
    }
    table = augmented.table
    assert table.resolve(EntityKind.TEAM, "the_odds_api", "Chelsea") == "eng.chelsea"
    assert table.resolve(EntityKind.TEAM, "the_odds_api", "ARSENAL") == "toa.arsenal"
    assert table.version == "t1+provisorio3"
    without = augment_aliases(CONFIG, NEEDS, fixtures, provisional_teams=False)
    assert without.table.lookup(EntityKind.TEAM, "the_odds_api", "Arsenal") is None


def test_missing_aliases_with_unique_suggestions_only() -> None:
    fixtures = [
        fixture("Arsenal", "Chelsea"),
        fixture("Manchester City", "Brighton and Hove Albion"),
        fixture("Chelsea B", "Arsenal"),
    ]
    missing = missing_team_aliases(CONFIG, fixtures)
    by_alias = {m.alias: m for m in missing}
    assert set(by_alias) == {"Arsenal", "Manchester City", "Brighton and Hove Albion", "Chelsea B"}
    assert by_alias["Arsenal"].suggestion == "eng.arsenal"  # sufixo igual ao slug
    assert by_alias["Manchester City"].suggestion == "eng.manchester_city"
    assert by_alias["Brighton and Hove Albion"].suggestion is None
    assert by_alias["Brighton and Hove Albion"].candidates == ()
    assert by_alias["Chelsea B"].suggestion == "esp.chelsea"  # mesmo nome noutra fonte
    snippet = missing_aliases_yaml(missing)
    assert "eng.arsenal" in snippet
    assert "Brighton" not in snippet
    merged = apply_suggestions(CONFIG, missing)
    assert merged.version == "t1+sugestoes"
    table = AliasTable.from_config(merged)
    assert table.resolve(EntityKind.TEAM, "the_odds_api", "Arsenal") == "eng.arsenal"
    assert missing_aliases_yaml(()) == ""


def test_load_alias_config_errors() -> None:
    with pytest.raises(ConfigurationError):
        load_alias_config("- a\n")
    with pytest.raises(ConfigurationError):
        load_alias_config("version: x\n")
