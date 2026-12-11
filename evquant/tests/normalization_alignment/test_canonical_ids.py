"""Resolução de aliases: determinística, versionada e fail-closed em colisões."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from evquant.core_contracts.errors import (
    CanonicalMappingError,
    CausalityViolationError,
    ConfigurationError,
)
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import (
    AvailabilityStatus,
    ContextKind,
    MarketKey,
    MarketKind,
    SourceContextRecord,
    SourceFixtureRecord,
    SourceOddsRecord,
    SourcePlayerStatsRecord,
    SourceResultRecord,
)
from evquant.normalization_alignment.canonical_ids import (
    AliasTable,
    EntityKind,
    match_id,
    normalize_alias,
    normalize_availability,
    normalize_fixture,
    normalize_fixture_batch,
    normalize_odds,
    normalize_odds_batch,
    normalize_player_stats,
    normalize_result,
    normalize_result_batch,
    player_id,
)

EXAMPLE = Path(__file__).resolve().parents[2] / "config" / "aliases.example.yaml"
KICKOFF = datetime(2026, 3, 1, 20, 0, tzinfo=UTC)
FETCHED = KICKOFF - timedelta(hours=2)

TABLE_DATA: dict[str, object] = {
    "version": "test-1",
    "competitions": {
        "eng.premier_league": {"the_odds_api": ["soccer_epl"], "football_data": ["E0"]}
    },
    "teams": {
        "eng.arsenal": {"the_odds_api": ["Arsenal"], "football_data": ["Arsenal"]},
        "eng.manchester_united": {
            "the_odds_api": ["Manchester United"],
            "football_data": ["Man United"],
        },
    },
    "books": {"pinnacle": {"the_odds_api": ["pinnacle"], "oddspapi": ["pinnacle+30"]}},
}


def table() -> AliasTable:
    return AliasTable.from_mapping(TABLE_DATA)


def source_fixture(home: str = "Arsenal", away: str = "Manchester United") -> SourceFixtureRecord:
    return SourceFixtureRecord(
        source="the_odds_api",
        source_event_id="ev1",
        competition_alias="soccer_epl",
        home_alias=home,
        away_alias=away,
        kickoff_utc=KICKOFF,
    )


def odds_record(**over: object) -> SourceOddsRecord:
    data: dict[str, object] = {
        "fixture": source_fixture(),
        "market": MarketKey(kind=MarketKind.ONE_X_TWO),
        "book_alias": "pinnacle",
        "odds": (2.0, 3.4, 3.9),
        "source_ts_utc": None,
        "fetched_at_utc": FETCHED,
        "effective_ts_utc": FETCHED,
        "flags": (QualityFlag.PROVIDER_STALE,),
    }
    data.update(over)
    return SourceOddsRecord.model_validate(data)


def test_normalize_alias() -> None:
    assert normalize_alias("  Atle\u0301tico   MADRID ") == "atlético madrid"
    with pytest.raises(ConfigurationError):
        normalize_alias("   ")


def test_resolution_is_case_space_and_unicode_insensitive() -> None:
    t = table()
    assert t.resolve(EntityKind.TEAM, "the_odds_api", "  manchester   UNITED ") == (
        "eng.manchester_united"
    )
    assert t.resolve(EntityKind.TEAM, "football_data", "Man United") == "eng.manchester_united"
    assert t.lookup(EntityKind.TEAM, "football_data", "Manchester United") is None
    assert t.version == "test-1"
    assert t.digest.startswith("sha256:")
    assert len(t) == 8


def test_unknown_alias_fails_closed() -> None:
    with pytest.raises(CanonicalMappingError, match="desconhecido"):
        table().resolve(EntityKind.TEAM, "the_odds_api", "Arsenal FC")


def test_collisions_are_rejected() -> None:
    data = dict(TABLE_DATA)
    data["teams"] = {
        "eng.arsenal": {"the_odds_api": ["Arsenal"]},
        "eng.arsenal_women": {"the_odds_api": ["ARSENAL"]},
    }
    with pytest.raises(CanonicalMappingError, match="colisão"):
        AliasTable.from_mapping(data)


def test_duplicate_alias_for_same_id_is_also_rejected() -> None:
    data = dict(TABLE_DATA)
    data["teams"] = {"eng.arsenal": {"the_odds_api": ["Arsenal", " arsenal"]}}
    with pytest.raises(CanonicalMappingError, match="colisão"):
        AliasTable.from_mapping(data)


@pytest.mark.parametrize(
    "bad",
    [
        {"version": "1", "competitions": {}, "teams": {"Bad:Id": {"x": ["a"]}}, "books": {}},
        {"version": "1", "competitions": {}, "teams": {}, "books": {}, "extra": {}},
        {"version": " ", "competitions": {}, "teams": {}, "books": {}},
        {"version": "1", "competitions": {}, "teams": {"ok": {"Bad-Source": ["a"]}}, "books": {}},
    ],
)
def test_invalid_tables(bad: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError):
        AliasTable.from_mapping(bad)


def test_digest_is_stable_and_sensitive() -> None:
    reordered = {
        "books": TABLE_DATA["books"],
        "teams": TABLE_DATA["teams"],
        "competitions": TABLE_DATA["competitions"],
        "version": "test-1",
    }
    assert AliasTable.from_mapping(reordered).digest == table().digest
    changed = dict(TABLE_DATA, version="test-2")
    assert AliasTable.from_mapping(changed).digest != table().digest


def test_example_yaml_is_valid_and_complete() -> None:
    t = AliasTable.from_yaml(EXAMPLE.read_text(encoding="utf-8"))
    for div in ("E0", "SP1", "I1", "D1", "F1", "P1"):
        assert t.lookup(EntityKind.COMPETITION, "football_data", div) is not None
    assert t.resolve(EntityKind.TEAM, "football_data", "Sp Lisbon") == "por.sporting_cp"
    assert t.resolve(EntityKind.TEAM, "football_data", "Nott'm Forest") == "eng.nottingham_forest"
    assert t.resolve(EntityKind.BOOK, "oddspapi", "pinnacle+30") == "pinnacle"
    with pytest.raises(ConfigurationError, match="mapeamento"):
        AliasTable.from_yaml("- a\n")


def test_match_id() -> None:
    assert match_id("eng.premier_league", "eng.arsenal", "eng.chelsea", KICKOFF) == (
        "eng.premier_league:2026-03-01:eng.arsenal:eng.chelsea"
    )
    late = datetime(2026, 3, 1, 23, 30, tzinfo=UTC)
    assert match_id("c", "h", "a", late) == match_id("c", "h", "a", KICKOFF)
    with pytest.raises(CanonicalMappingError):
        match_id("c", "h", "h", KICKOFF)
    with pytest.raises(CanonicalMappingError):
        match_id("c:x", "h", "a", KICKOFF)


def test_normalize_fixture_and_odds() -> None:
    fixture = normalize_fixture(table(), source_fixture())
    assert fixture.match_id == "eng.premier_league:2026-03-01:eng.arsenal:eng.manchester_united"
    quote = normalize_odds(table(), odds_record(), source_priority=1, ingestion_seq_id=9)
    assert quote.match_id == fixture.match_id
    assert quote.book_id == "pinnacle"
    assert quote.source == "the_odds_api"
    assert (quote.source_priority, quote.ingestion_seq_id) == (1, 9)
    assert quote.flags == (QualityFlag.PROVIDER_STALE,)
    assert quote.effective_ts_utc == FETCHED


def test_batches_collect_unresolved() -> None:
    fixtures = normalize_fixture_batch(
        table(), [source_fixture(), source_fixture(home="Unknown FC")]
    )
    assert len(fixtures.fixtures) == 1
    assert len(fixtures.unresolved) == 1
    assert "Unknown FC" in fixtures.unresolved[0].reason

    odds = normalize_odds_batch(
        table(),
        [(odds_record(), 3), (odds_record(book_alias="bet365"), 3)],
        {"the_odds_api": 1},
    )
    assert [q.ingestion_seq_id for q in odds.quotes] == [3]
    assert len(odds.unresolved) == 1
    with pytest.raises(ConfigurationError, match="prioridade"):
        normalize_odds_batch(table(), [(odds_record(), 3)], {})


def test_same_match_id_with_different_kickoff_is_rejected() -> None:
    moved = source_fixture().model_copy(update={"kickoff_utc": KICKOFF + timedelta(hours=1)})
    with pytest.raises(CanonicalMappingError, match="kickoffs diferentes"):
        normalize_fixture_batch(table(), [source_fixture(), moved])


def result_record(home_goals: int = 2, away_goals: int = 1, **over: object) -> SourceResultRecord:
    data: dict[str, object] = {
        "fixture": source_fixture(),
        "home_goals": home_goals,
        "away_goals": away_goals,
        "fetched_at_utc": KICKOFF + timedelta(hours=3),
        "effective_ts_utc": KICKOFF + timedelta(hours=3),
    }
    data.update(over)
    return SourceResultRecord.model_validate(data)


def test_normalize_result_shares_the_match_id() -> None:
    result = normalize_result(table(), result_record())
    fixture = normalize_fixture(table(), source_fixture())
    assert result.match_id == fixture.match_id
    assert (result.home_team_id, result.away_team_id) == ("eng.arsenal", "eng.manchester_united")
    assert (result.home_goals, result.away_goals) == (2, 1)


def test_result_before_kickoff_is_rejected_at_the_source() -> None:
    with pytest.raises(CausalityViolationError):
        result_record(effective_ts_utc=KICKOFF)


def test_result_batch_dedupes_keeps_earliest_and_rejects_contradictions() -> None:
    early = result_record(effective_ts_utc=KICKOFF + timedelta(hours=2))
    late = result_record(effective_ts_utc=KICKOFF + timedelta(days=1))
    unknown = result_record(fixture=source_fixture(home="Unknown FC"))
    batch = normalize_result_batch(table(), [late, early, unknown])
    assert len(batch.results) == 1
    assert batch.results[0].effective_ts_utc == KICKOFF + timedelta(hours=2)
    assert len(batch.unresolved) == 1
    with pytest.raises(CanonicalMappingError, match="contraditórios"):
        normalize_result_batch(table(), [early, result_record(1, 1)])


# --------------------------------------------------------------------------- jogadores


def context_record(**over: object) -> SourceContextRecord:
    data: dict[str, object] = {
        "fixture": source_fixture(),
        "kind": ContextKind.INJURY,
        "team_alias": "Arsenal",
        "player_alias": " 865 ",
        "player_name": "D. Costa",
        "source_ts_utc": None,
        "fetched_at_utc": FETCHED,
        "effective_ts_utc": FETCHED,
    }
    data.update(over)
    return SourceContextRecord.model_validate(data)


def stats_record(**over: object) -> SourcePlayerStatsRecord:
    after = KICKOFF + timedelta(hours=3)
    data: dict[str, object] = {
        "fixture": source_fixture(),
        "team_alias": "Manchester United",
        "player_alias": "17",
        "minutes": 78,
        "shots_total": 2,
        "key_passes": 3,
        "fetched_at_utc": after,
        "effective_ts_utc": after,
    }
    data.update(over)
    return SourcePlayerStatsRecord.model_validate(data)


def test_player_id() -> None:
    assert player_id("api_football", " 865 ") == "api_football:865"
    for source, alias in (("", "1"), ("api_football", "  ")):
        with pytest.raises(CanonicalMappingError, match="jogador"):
            player_id(source, alias)


def test_absence_without_status_is_out() -> None:
    record = normalize_availability(table(), context_record())
    assert record.status is AvailabilityStatus.OUT
    assert (record.team_id, record.player_id) == ("eng.arsenal", "the_odds_api:865")
    assert record.match_id == normalize_fixture(table(), source_fixture()).match_id
    assert record.kickoff_utc == KICKOFF
    assert record.effective_ts_utc == FETCHED
    doubtful = normalize_availability(table(), context_record(status=AvailabilityStatus.DOUBTFUL))
    assert doubtful.status is AvailabilityStatus.DOUBTFUL
    lineup = normalize_availability(
        table(),
        context_record(kind=ContextKind.LINEUP, status=AvailabilityStatus.BENCH),
    )
    assert (lineup.kind, lineup.status) == (ContextKind.LINEUP, AvailabilityStatus.BENCH)


def test_lineup_needs_lineup_status() -> None:
    with pytest.raises(ValueError, match="onze exige"):
        context_record(kind=ContextKind.LINEUP)
    with pytest.raises(ValueError, match="não pode ter estado"):
        context_record(status=AvailabilityStatus.STARTING)


def test_player_team_must_play_the_match() -> None:
    teams = TABLE_DATA["teams"]
    assert isinstance(teams, dict)
    data = {**TABLE_DATA, "teams": {**teams, "eng.chelsea": {"the_odds_api": ["Chelsea"]}}}
    other = AliasTable.from_mapping(data)
    with pytest.raises(CanonicalMappingError, match="não joga"):
        normalize_availability(other, context_record(team_alias="Chelsea"))
    with pytest.raises(CanonicalMappingError):
        normalize_availability(table(), context_record(team_alias="Desconhecida"))


def test_player_stats_attack_involvement_never_assumes_zero() -> None:
    full = normalize_player_stats(table(), stats_record())
    assert full is not None
    assert full.attack_involvement == 5.0
    assert (full.team_id, full.player_id, full.minutes) == (
        "eng.manchester_united",
        "the_odds_api:17",
        78,
    )
    for missing in ({"shots_total": None}, {"key_passes": None}):
        partial = normalize_player_stats(table(), stats_record(**missing))
        assert partial is not None
        assert partial.attack_involvement is None
    assert normalize_player_stats(table(), stats_record(minutes=None)) is None


def test_player_stats_before_kickoff_is_look_ahead() -> None:
    with pytest.raises(CausalityViolationError):
        stats_record(fetched_at_utc=KICKOFF, effective_ts_utc=KICKOFF)
