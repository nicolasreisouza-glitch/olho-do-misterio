"""Adaptador soccerdata/Understat: parser puro das colunas confirmadas e casca sem rede."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

import pytest

from evquant.core_contracts.errors import ConfigurationError
from evquant.core_contracts.quality import QualityFlag
from evquant.ingestion_cache.adapters import soccerdata_adapter
from evquant.ingestion_cache.adapters.soccerdata_adapter import (
    REQUIRED_COLUMNS,
    UnderstatConfig,
    canonical_xg_rows,
    parse_team_match_stats,
    read_understat_rows,
)

CONFIG = UnderstatConfig(source_timezone="Europe/London")


def row(**over: object) -> dict[str, object]:
    data: dict[str, object] = {
        "league": "ENG-Premier League",
        "season": "2526",
        "game": "2025-08-15 Liverpool-Bournemouth",
        "league_id": 1,
        "season_id": 2025,
        "game_id": 26602,
        "date": datetime(2025, 8, 15, 20, 0),
        "home_team_id": 87,
        "away_team_id": 73,
        "home_team": "Liverpool",
        "away_team": "Bournemouth",
        "home_goals": 4,
        "away_goals": 2,
        "home_xg": 2.71,
        "away_xg": 1.12,
        "home_np_xg": 2.05,
        "away_np_xg": 1.12,
    }
    data.update(over)
    return data


def test_parses_npxg_pairs_with_conservative_availability() -> None:
    report = parse_team_match_stats([row()], config=CONFIG)
    assert report.rejected == ()
    (match,) = report.records
    kickoff = datetime(2025, 8, 15, 19, 0, tzinfo=UTC)  # 20:00 BST
    assert match.fixture.kickoff_utc == kickoff
    assert match.home.npxg_for == 2.05
    assert match.home.npxg_against == 1.12
    assert match.away.npxg_for == 1.12
    assert match.away.npxg_against == 2.05
    assert match.home.xgot_for is None  # o Understat não tem xGOT
    assert match.home.effective_ts_utc == kickoff + timedelta(hours=24)
    assert QualityFlag.BACKFILL_PROXY_TS in match.home.flags
    assert match.home.match_id == "understat:26602"
    assert (match.home.is_home, match.away.is_home) == (True, False)


def test_missing_values_become_none_and_bad_rows_are_rejected() -> None:
    rows = [
        row(game_id=1, home_np_xg=None),
        row(game_id=2, away_np_xg=math.nan),
        row(game_id=3, home_np_xg="2.0"),
        row(game_id=4, home_np_xg=-0.1),
        row(game_id=5, date=datetime(2025, 8, 15, 20, 0, tzinfo=UTC)),
        row(game_id=6, home_team=""),
        row(game_id=7, away_team="Liverpool"),
        row(game_id=True),
    ]
    report = parse_team_match_stats(rows, config=CONFIG)
    assert [m.fixture.source_event_id for m in report.records] == ["1", "2"]
    assert report.records[0].home.npxg_for is None
    assert report.records[1].away.npxg_for is None
    assert len(report.rejected) == 6


def test_missing_columns_fail_the_whole_read() -> None:
    broken = row()
    del broken["home_np_xg"]
    with pytest.raises(ConfigurationError, match="home_np_xg"):
        parse_team_match_stats([broken], config=CONFIG)
    assert "away_np_xg" in REQUIRED_COLUMNS


def test_config_validation() -> None:
    with pytest.raises(ConfigurationError, match="fuso"):
        UnderstatConfig(source_timezone="Marte/Olimpo")
    with pytest.raises(ConfigurationError, match="lag"):
        UnderstatConfig(source_timezone="UTC", availability_lag=timedelta(0))


def test_canonical_rows_never_guess_ids() -> None:
    report = parse_team_match_stats([row(), row(game_id=7, home_team="Arsenal")], config=CONFIG)
    rows, rejected = canonical_xg_rows(
        report.records,
        team_ids={"Liverpool": "eng.liverpool", "Bournemouth": "eng.bournemouth"},
        match_ids={"26602": "eng.premier_league:2025-08-15:eng.liverpool:eng.bournemouth"},
    )
    assert [(r.team_id, r.opponent_id) for r in rows] == [
        ("eng.liverpool", "eng.bournemouth"),
        ("eng.bournemouth", "eng.liverpool"),
    ]
    assert {r.match_id for r in rows} == {
        "eng.premier_league:2025-08-15:eng.liverpool:eng.bournemouth"
    }
    assert len(rejected) == 1


class _Frame:
    def __init__(self, records: list[dict[str, object]]) -> None:
        self.records = records
        self.reset = False

    def reset_index(self) -> _Frame:
        self.reset = True
        return self

    def to_dict(self, orient: str) -> list[dict[str, object]]:
        assert orient == "records"
        return self.records


class _Reader:
    def __init__(self) -> None:
        self.calls: list[bool] = []
        self.frame = _Frame([row()])

    def read_team_match_stats(self, force_cache: bool = False) -> _Frame:
        self.calls.append(force_cache)
        return self.frame


def test_shell_reads_records_through_the_protocol() -> None:
    reader = _Reader()
    records = read_understat_rows(reader, force_cache=True)
    assert reader.calls == [True]
    assert reader.frame.reset
    assert parse_team_match_stats(records, config=CONFIG).records


def test_reader_factory_imports_lazily() -> None:
    created: list[tuple[list[str], list[str]]] = []

    class FakeUnderstat:
        def __init__(self, leagues: list[str], seasons: list[str]) -> None:
            created.append((leagues, seasons))

    class FakeModule:
        Understat = FakeUnderstat

    def fake_import(name: str) -> object:
        assert name == "soccerdata"
        return FakeModule

    reader = soccerdata_adapter.understat_reader(
        ["ENG-Premier League"], ["2526"], import_module=fake_import
    )
    assert isinstance(reader, FakeUnderstat)
    assert created == [(["ENG-Premier League"], ["2526"])]

    def missing(name: str) -> object:
        raise ImportError(name)

    with pytest.raises(ConfigurationError, match="não instalado"):
        soccerdata_adapter.understat_reader(["ENG-Premier League"], ["2526"], import_module=missing)
