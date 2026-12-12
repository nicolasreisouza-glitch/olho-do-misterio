"""Adaptador API-Football v3 com respostas na forma documentada (exemplos oficiais)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, date, datetime, timedelta

import pytest

from evquant.core_contracts.errors import ConfigurationError, SourcePayloadError
from evquant.core_contracts.schemas import (
    AvailabilityStatus,
    ContextKind,
    SourceFixtureRecord,
    SourceResultRecord,
)
from evquant.ingestion_cache.adapters.api_football import (
    API_KEY_HEADER,
    INJURY_STATUS,
    ApiFootballAdapter,
    competition_alias,
)
from evquant.ingestion_cache.ports import HttpResponse, ResponseKind

SECRET = "apifootball-secret-key"
FETCHED = datetime(2026, 3, 1, 22, 0, tzinfo=UTC)


def adapter(**kwargs: str | None) -> ApiFootballAdapter:
    return ApiFootballAdapter(api_key=SECRET, **kwargs)


def envelope(endpoint: str, response: Sequence[object], **over: object) -> bytes:
    data: dict[str, object] = {
        "get": endpoint,
        "parameters": {},
        "errors": [],
        "results": len(response),
        "paging": {"current": 1, "total": 1},
        "response": response,
    }
    data.update(over)
    return json.dumps(data).encode("utf-8")


def fixture_item(
    fid: int = 239625,
    *,
    short: str = "FT",
    when: str = "2026-03-01T15:00:00+00:00",
    stamp: int = 1772377200,
    fulltime: tuple[int | None, int | None] = (2, 1),
) -> dict[str, object]:
    return {
        "fixture": {
            "id": fid,
            "referee": None,
            "timezone": "UTC",
            "date": when,
            "timestamp": stamp,
            "periods": {"first": None, "second": None},
            "venue": {"id": 1, "name": "X", "city": "Y"},
            "status": {"long": "Match Finished", "short": short, "elapsed": 90, "extra": None},
        },
        "league": {
            "id": 39,
            "name": "Premier League",
            "country": "England",
            "season": 2025,
            "round": "Regular Season - 28",
        },
        "teams": {
            "home": {"id": 42, "name": "Arsenal", "logo": "l", "winner": True},
            "away": {"id": 49, "name": "Chelsea", "logo": "l", "winner": False},
        },
        "goals": {"home": fulltime[0], "away": fulltime[1]},
        "score": {
            "halftime": {"home": 1, "away": 0},
            "fulltime": {"home": fulltime[0], "away": fulltime[1]},
            "extratime": {"home": None, "away": None},
            "penalty": {"home": None, "away": None},
        },
    }


# --------------------------------------------------------------------------- pedidos


def test_requests_use_the_secret_header_only() -> None:
    request = adapter().build_fixtures_request(
        league_id=39, season=2025, date_from=date(2026, 3, 1), date_to=date(2026, 3, 8)
    )
    assert request.url == "https://v3.football.api-sports.io/fixtures"
    assert dict(request.params) == {
        "league": "39",
        "season": "2025",
        "from": "2026-03-01",
        "to": "2026-03-08",
        "timezone": "UTC",
    }
    assert request.headers == ((API_KEY_HEADER, SECRET),)
    assert SECRET not in request.request_key()
    assert SECRET not in repr(request)
    assert SECRET not in repr(adapter())


def test_request_builders_validate_inputs() -> None:
    a = adapter()
    with pytest.raises(ConfigurationError, match="juntos"):
        a.build_fixtures_request(league_id=39, season=2025, date_from=date(2026, 3, 1))
    with pytest.raises(ConfigurationError, match="invertido"):
        a.build_fixtures_request(
            league_id=39, season=2025, date_from=date(2026, 3, 8), date_to=date(2026, 3, 1)
        )
    with pytest.raises(ConfigurationError, match="20"):
        a.build_context_request([str(i) for i in range(21)])
    with pytest.raises(ConfigurationError, match="inteiros"):
        a.build_context_request(["12", "abc"])
    with pytest.raises(ConfigurationError, match="inteiros"):
        a.build_fixtures_by_ids_request(["1", "1"])
    assert dict(a.build_context_request(["1", "2", "3"]).params) == {"ids": "1-2-3"}
    assert a.build_statistics_request("215662").url.endswith("/fixtures/statistics")
    with pytest.raises(ConfigurationError):
        ApiFootballAdapter(api_key=" ")
    with pytest.raises(ConfigurationError):
        competition_alias(0, 2025)


def test_request_cost_is_one_except_status() -> None:
    a = adapter()
    assert a.request_cost(a.build_context_request(["1"])) == 1
    status = a.build_status_request()
    assert status.url == "https://v3.football.api-sports.io/status"
    assert status.params == ()
    assert a.request_cost(status) == 0
    assert SECRET not in status.request_key()


# --------------------------------------------------------------------------- respostas


def headers(day: int | None, minute: int | None) -> tuple[tuple[str, str], ...]:
    out = [("x-ratelimit-requests-limit", "100")]
    if day is not None:
        out.append(("x-ratelimit-requests-remaining", str(day)))
    out.append(("x-ratelimit-limit", "10"))
    if minute is not None:
        out.append(("x-ratelimit-remaining", str(minute)))
    return tuple(out)


@pytest.mark.parametrize(
    ("status", "body", "day", "minute", "kind"),
    [
        (200, envelope("fixtures", []), 50, 9, ResponseKind.OK),
        (204, b"", 50, 9, ResponseKind.OK),
        (
            200,
            envelope("fixtures", [], errors={"requests": "limite"}),
            0,
            9,
            ResponseKind.QUOTA_EXHAUSTED,
        ),
        (429, b"", 10, 0, ResponseKind.RATE_LIMITED),
        (
            200,
            envelope("fixtures", [], errors={"rateLimit": "x"}),
            10,
            0,
            ResponseKind.RATE_LIMITED,
        ),
        (499, b"", 10, 5, ResponseKind.SERVER_ERROR),
        (500, b"", 10, 5, ResponseKind.SERVER_ERROR),
        (
            200,
            envelope("fixtures", [], errors={"token": "inválido"}),
            10,
            5,
            ResponseKind.CLIENT_ERROR,
        ),
    ],
)
def test_classify(status: int, body: bytes, day: int, minute: int, kind: ResponseKind) -> None:
    result = adapter().classify(HttpResponse(status, body, headers(day, minute)))
    assert result.kind is kind


def test_quota_observation_from_daily_headers() -> None:
    quota = adapter().quota_observation(HttpResponse(200, b"", headers(37, 9)))
    assert quota is not None
    assert (quota.remaining, quota.limit, quota.used) == (37, 100, 63)
    assert adapter().quota_observation(HttpResponse(200, b"")) is None


def test_fixtures_and_results() -> None:
    body = envelope(
        "fixtures",
        [
            fixture_item(),
            fixture_item(2, short="NS", fulltime=(None, None)),
            fixture_item(3, short="PST", fulltime=(None, None)),
            fixture_item(4, short="AET", fulltime=(1, 1)),
            fixture_item(5, short="FT", fulltime=(None, None)),
            fixture_item(6, stamp=1772377260),  # timestamp ≠ date
            {"fixture": {"id": "x"}},
        ],
    )
    a = adapter()
    fixtures = a.parse_fixtures(body, fetched_at_utc=FETCHED)
    assert [f.source_event_id for f in fixtures.records] == ["239625", "2", "4", "5"]
    assert fixtures.skipped == 1  # adiado
    first = fixtures.records[0]
    assert (first.home_alias, first.away_alias, first.competition_alias) == (
        "Arsenal",
        "Chelsea",
        "39",
    )
    assert first.kickoff_utc == datetime(2026, 3, 1, 15, 0, tzinfo=UTC)
    assert {r.locator for r in fixtures.rejected} == {"jogo 6", "jogo #6"}

    results = a.parse_results(body, fetched_at_utc=FETCHED)
    assert [(r.fixture.source_event_id, r.home_goals, r.away_goals) for r in results.records] == [
        ("239625", 2, 1)
    ]
    assert results.records[0].effective_ts_utc == FETCHED
    reasons = {r.locator: r.reason for r in results.rejected}
    assert "90'" in reasons["jogo 4"]
    assert "fulltime" in reasons["jogo 5"]
    assert results.skipped == 2  # NS e PST


def test_result_fetched_before_kickoff_is_rejected_not_raised() -> None:
    body = envelope("fixtures", [fixture_item()])
    early = datetime(2026, 3, 1, 14, 0, tzinfo=UTC)
    report = adapter().parse_results(body, fetched_at_utc=early)
    assert report.records == ()
    assert "kickoff" in report.rejected[0].reason


def test_envelope_errors_and_paging() -> None:
    a = adapter()
    with pytest.raises(SourcePayloadError, match="JSON"):
        a.parse_fixtures(b"<html>", fetched_at_utc=FETCHED)
    with pytest.raises(SourcePayloadError, match="esperado"):
        a.parse_fixtures(envelope("injuries", []), fetched_at_utc=FETCHED)
    with pytest.raises(SourcePayloadError, match="erros"):
        a.parse_fixtures(envelope("fixtures", [], errors=["x"]), fetched_at_utc=FETCHED)
    paged = a.parse_fixtures(
        envelope("fixtures", [fixture_item()], paging={"current": 1, "total": 3}),
        fetched_at_utc=FETCHED,
    )
    assert paged.rejected[0].locator == "paging"


STATISTICS = [
    {
        "team": {"id": 463, "name": "Aldosivi", "logo": "l"},
        "statistics": [
            {"type": "Shots on Goal", "value": 3},
            {"type": "Ball Possession", "value": "32%"},
            {"type": "Goalkeeper Saves", "value": None},
            {"type": "expected_goals", "value": "1.27"},
            {"type": "Fouls", "value": "muitas"},
        ],
    }
]


def test_statistics_parse_documented_types_only() -> None:
    report = adapter().parse_statistics(
        envelope("fixtures/statistics", STATISTICS),
        source_event_id="215662",
        fetched_at_utc=FETCHED,
    )
    values = {s.type: s.value for s in report.records}
    assert values == {"Shots on Goal": 3.0, "Ball Possession": 32.0, "Goalkeeper Saves": None}
    assert report.skipped == 1  # xG não documentado: ignorado até ser confirmado
    assert report.rejected[0].locator == "Aldosivi/Fouls"


def test_configured_xg_type_must_still_be_numeric() -> None:
    a = adapter(xg_stat_type="expected_goals")
    report = a.parse_statistics(
        envelope("fixtures/statistics", STATISTICS),
        source_event_id="215662",
        fetched_at_utc=FETCHED,
    )
    assert "expected_goals" in {r.locator.split("/")[1] for r in report.rejected}
    with pytest.raises(ConfigurationError):
        ApiFootballAdapter(api_key=SECRET, xg_stat_type=" ")


def test_injuries_need_a_known_fixture() -> None:
    item = {
        "player": {
            "id": 865,
            "name": "D. Costa",
            "photo": "p",
            "type": "Missing Fixture",
            "reason": "Broken ankle",
        },
        "team": {"id": 42, "name": "Arsenal", "logo": "l"},
        "fixture": {
            "id": 239625,
            "timezone": "UTC",
            "date": "2026-03-01T15:00:00+00:00",
            "timestamp": 1772377200,
        },
        "league": {
            "id": 39,
            "season": 2025,
            "name": "PL",
            "country": "England",
            "logo": "l",
            "flag": None,
        },
    }
    other_team = {**item, "team": {"id": 1, "name": "Outra", "logo": "l"}}
    unknown = {**item, "fixture": {**item["fixture"], "id": 1}}
    fixture = SourceFixtureRecord(
        source="api_football",
        source_event_id="239625",
        competition_alias="39",
        home_alias="Arsenal",
        away_alias="Chelsea",
        kickoff_utc=datetime(2026, 3, 1, 15, 0, tzinfo=UTC),
    )
    fetched = FETCHED - timedelta(days=1)
    report = adapter().parse_context(
        envelope("injuries", [item, other_team, unknown, {"player": {}}]),
        fetched_at_utc=fetched,
        fixtures={"239625": fixture},
    )
    assert len(report.records) == 1
    record = report.records[0]
    assert record.kind is ContextKind.INJURY
    assert record.detail == "Missing Fixture: Broken ankle"
    assert record.effective_ts_utc == fetched
    assert record.source_ts_utc is None
    reasons = " ".join(r.reason for r in report.rejected)
    assert "fora do jogo" in reasons
    assert "desconhecido" in reasons
    assert "inválido" in reasons


# --------------------------------------------------------------------------- onzes e jogadores

KICKOFF = datetime(2026, 3, 1, 15, 0, tzinfo=UTC)
FIXTURE = SourceFixtureRecord(
    source="api_football",
    source_event_id="239625",
    competition_alias="39",
    home_alias="Arsenal",
    away_alias="Chelsea",
    kickoff_utc=KICKOFF,
)


def test_injury_types_map_to_documented_statuses() -> None:
    assert INJURY_STATUS == {
        "Missing Fixture": AvailabilityStatus.OUT,
        "Questionable": AvailabilityStatus.DOUBTFUL,
    }
    base = {
        "player": {"id": 7, "name": "B. Saka", "photo": "p", "type": "Questionable", "reason": ""},
        "team": {"id": 42, "name": "Arsenal", "logo": "l"},
        "fixture": {
            "id": 239625,
            "timezone": "UTC",
            "date": "2026-03-01T15:00:00+00:00",
            "timestamp": 1772377200,
        },
        "league": {"id": 39, "season": 2025, "name": "PL", "country": "E", "logo": "l"},
    }
    odd = {**base, "player": {**base["player"], "id": 8, "type": "Rumoured"}}
    report = adapter().parse_context(
        envelope("injuries", [base, odd]),
        fetched_at_utc=KICKOFF - timedelta(hours=5),
        fixtures={"239625": FIXTURE},
    )
    (record,) = report.records
    assert (record.player_alias, record.player_name, record.status) == (
        "7",
        "B. Saka",
        AvailabilityStatus.DOUBTFUL,
    )
    assert "não documentado" in report.rejected[0].reason


def test_lineup_and_players_requests() -> None:
    a = adapter()
    lineups = a.build_lineups_request("239625")
    assert lineups.url == "https://v3.football.api-sports.io/fixtures/lineups"
    assert dict(lineups.params) == {"fixture": "239625"}
    players = a.build_players_request("239625")
    assert players.url == "https://v3.football.api-sports.io/fixtures/players"
    assert dict(players.params) == {"fixture": "239625"}
    assert a.request_cost(lineups) == a.request_cost(players) == 1
    with pytest.raises(ConfigurationError, match="inteiros"):
        a.build_lineups_request("x")


def _entry(pid: int | None, name: str) -> dict[str, object]:
    return {"player": {"id": pid, "name": name, "number": 9, "pos": "F", "grid": "4:1"}}


LINEUPS = [
    {
        "team": {"id": 42, "name": "Arsenal", "logo": "l", "colors": None},
        "formation": "4-3-3",
        "startXI": [_entry(1, "D. Raya"), _entry(7, "B. Saka"), _entry(None, "Sem Ficha")],
        "substitutes": [_entry(29, "K. Havertz")],
        "coach": {"id": 1, "name": "M. Arteta", "photo": "p"},
    },
    {
        "team": {"id": 1, "name": "Outra", "logo": "l", "colors": None},
        "formation": "4-4-2",
        "startXI": [_entry(2, "X")],
        "substitutes": [],
        "coach": {"id": 2, "name": "Y", "photo": "p"},
    },
    {"team": {"id": 49}},
]


def test_parse_lineups() -> None:
    fetched = KICKOFF - timedelta(minutes=35)
    report = adapter().parse_lineups(
        envelope("fixtures/lineups", LINEUPS), fixture=FIXTURE, fetched_at_utc=fetched
    )
    got = [(r.player_alias, r.player_name, r.status) for r in report.records]
    assert got == [
        ("1", "D. Raya", AvailabilityStatus.STARTING),
        ("7", "B. Saka", AvailabilityStatus.STARTING),
        ("29", "K. Havertz", AvailabilityStatus.BENCH),
    ]
    assert all(r.kind is ContextKind.LINEUP for r in report.records)
    assert all(r.effective_ts_utc == fetched for r in report.records)
    reasons = {r.locator: r.reason for r in report.rejected}
    assert reasons["onze Arsenal/Sem Ficha"] == "jogador sem id"
    assert reasons["onze Outra"] == "equipa fora do jogo"
    assert "bloco inválido" in reasons["onze #2"]


@pytest.mark.parametrize("after", [timedelta(0), timedelta(minutes=5)])
def test_lineup_read_at_or_after_kickoff_is_useless(after: timedelta) -> None:
    report = adapter().parse_lineups(
        envelope("fixtures/lineups", LINEUPS), fixture=FIXTURE, fetched_at_utc=KICKOFF + after
    )
    assert report.records == ()
    assert "depois do kickoff" in report.rejected[0].reason


def _player(pid: int, name: str, minutes: int | None, shots: int | None, key: int | None) -> object:
    return {
        "player": {"id": pid, "name": name, "photo": "p"},
        "statistics": [
            {
                "games": {"minutes": minutes, "number": 7, "position": "F", "rating": "7.1"},
                "shots": {"total": shots, "on": 1},
                "goals": {"total": None, "conceded": 0},
                "passes": {"total": 30, "key": key, "accuracy": "80"},
            }
        ],
    }


PLAYERS = [
    {
        "team": {"id": 42, "name": "Arsenal", "logo": "l", "update": "2026-03-01T17:00:00+00:00"},
        "players": [
            _player(7, "B. Saka", 90, 4, 3),
            _player(29, "K. Havertz", 25, None, 1),
            _player(30, "Não Jogou", None, None, None),
            {"player": {"id": 31, "name": "Sem Estatística", "photo": "p"}, "statistics": []},
            _player(32, "Minutos Absurdos", 400, 0, 0),
        ],
    },
    {"team": {"id": 1, "name": "Outra", "logo": "l"}, "players": []},
    {"team": {"id": 49, "name": "Chelsea", "logo": "l"}, "players": "x"},
]


def _ft_result(fetched: datetime) -> SourceResultRecord:
    return SourceResultRecord(
        fixture=FIXTURE,
        home_goals=2,
        away_goals=1,
        fetched_at_utc=fetched,
        effective_ts_utc=fetched,
    )


def test_parse_player_stats() -> None:
    ft = KICKOFF + timedelta(hours=2)
    report = adapter().parse_player_stats(
        envelope("fixtures/players", PLAYERS), result=_ft_result(ft), fetched_at_utc=ft
    )
    got = [(r.player_alias, r.minutes, r.shots_total, r.key_passes) for r in report.records]
    assert got == [("7", 90, 4, 3), ("29", 25, None, 1), ("30", None, None, None)]
    assert report.skipped == 1
    reasons = {r.locator: r.reason for r in report.rejected}
    assert "estatística inválida" in reasons["Arsenal/Minutos Absurdos"]
    assert reasons["jogadores Outra"] == "equipa fora do jogo"
    assert "bloco inválido" in reasons["equipa #2"]


def test_player_stats_read_before_full_time_are_partial() -> None:
    ft = KICKOFF + timedelta(hours=2)
    report = adapter().parse_player_stats(
        envelope("fixtures/players", PLAYERS),
        result=_ft_result(ft),
        fetched_at_utc=ft - timedelta(minutes=1),
    )
    assert report.records == ()
    assert "parciais" in report.rejected[0].reason
