"""Adaptador The Odds API v4 com respostas na forma documentada."""

from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta

import pytest

from evquant.core_contracts.errors import ConfigurationError, SourcePayloadError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import MarketKind
from evquant.ingestion_cache.adapters.the_odds_api import TheOddsApiAdapter
from evquant.ingestion_cache.ports import HttpResponse, OddsQuery, ResponseKind

FETCHED = datetime(2026, 3, 1, 12, 0, tzinfo=UTC)
SECRET = "toa-secret-key"


def adapter() -> TheOddsApiAdapter:
    return TheOddsApiAdapter(api_key=SECRET)


def event(**over: object) -> dict[str, object]:
    data: dict[str, object] = {
        "id": "e912304de2b2ce35b473ce2ecd3d1502",
        "sport_key": "soccer_epl",
        "sport_title": "EPL",
        "commence_time": "2026-03-01T15:00:00Z",
        "home_team": "Arsenal",
        "away_team": "Chelsea",
        "bookmakers": [
            {
                "key": "pinnacle",
                "title": "Pinnacle",
                "last_update": "2026-03-01T11:58:00Z",
                "markets": [
                    {
                        "key": "h2h",
                        "last_update": "2026-03-01T11:59:30Z",
                        "outcomes": [
                            {"name": "Chelsea", "price": 3.9},
                            {"name": "Arsenal", "price": 2.0},
                            {"name": "Draw", "price": 3.4},
                        ],
                    },
                    {
                        "key": "totals",
                        "last_update": "2026-03-01T11:59:00Z",
                        "outcomes": [
                            {"name": "Over", "price": 1.9, "point": 2.5},
                            {"name": "Under", "price": 1.95, "point": 2.5},
                        ],
                    },
                    {
                        "key": "spreads",
                        "last_update": "2026-03-01T12:00:05Z",
                        "outcomes": [
                            {"name": "Arsenal", "price": 1.93, "point": -0.5},
                            {"name": "Chelsea", "price": 1.97, "point": 0.5},
                        ],
                    },
                ],
            }
        ],
    }
    data.update(over)
    return data


def body(*events: dict[str, object]) -> bytes:
    return json.dumps(list(events)).encode()


class TestRequests:
    def test_odds_request_with_bookmakers(self) -> None:
        request = adapter().build_odds_request(
            OddsQuery(
                competition_aliases=("soccer_epl",),
                markets=(MarketKind.ONE_X_TWO, MarketKind.OVER_UNDER, MarketKind.ONE_X_TWO),
                book_aliases=("pinnacle",),
                commence_from_utc=datetime(2026, 3, 1, 0, 0, 30, 999, tzinfo=UTC),
                commence_to_utc=datetime(2026, 3, 8, tzinfo=UTC),
            )
        )
        assert request.url == "https://api.the-odds-api.com/v4/sports/soccer_epl/odds/"
        params = dict(request.params)
        assert params == {
            "markets": "h2h,totals",
            "oddsFormat": "decimal",
            "dateFormat": "iso",
            "bookmakers": "pinnacle",
            "commenceTimeFrom": "2026-03-01T00:00:30Z",
            "commenceTimeTo": "2026-03-08T00:00:00Z",
        }
        assert SECRET not in request.request_key()
        assert SECRET not in repr(request)
        assert dict(request.headers)["x-api-key"] == SECRET
        assert adapter().request_cost(request) == 2  # 2 mercados × 1 região (≤ 10 casas)

    def test_cost_with_regions_and_many_bookmakers(self) -> None:
        by_region = adapter().build_odds_request(
            OddsQuery(("soccer_epl",), markets=(MarketKind.ONE_X_TWO,), regions=("eu", "uk"))
        )
        assert dict(by_region.params)["regions"] == "eu,uk"
        assert adapter().request_cost(by_region) == 2
        books = tuple(f"b{i}" for i in range(11))
        many = adapter().build_odds_request(
            OddsQuery(("soccer_epl",), markets=(MarketKind.ASIAN_HANDICAP,), book_aliases=books)
        )
        assert dict(many.params)["markets"] == "spreads"
        assert adapter().request_cost(many) == 2  # 11 casas = 2 regiões

    @pytest.mark.parametrize(
        "query",
        [
            OddsQuery(("soccer_epl", "soccer_spain_la_liga"), regions=("eu",)),
            OddsQuery(("soccer_epl",)),
            OddsQuery(("soccer_epl",), markets=(), regions=("eu",)),
            OddsQuery(("../x",), regions=("eu",)),
        ],
    )
    def test_invalid_queries(self, query: OddsQuery) -> None:
        with pytest.raises(ConfigurationError):
            adapter().build_odds_request(query)

    def test_free_sports_and_events_requests(self) -> None:
        a = adapter()
        sports = a.build_sports_request()
        assert sports.url == "https://api.the-odds-api.com/v4/sports/"
        assert a.request_cost(sports) == 0
        events = a.build_events_request("soccer_uefa_champs_league")
        assert (
            events.url == "https://api.the-odds-api.com/v4/sports/soccer_uefa_champs_league/events/"
        )
        assert dict(events.params) == {"dateFormat": "iso"}
        assert a.request_cost(events) == 0
        for request in (sports, events):
            assert dict(request.headers)["x-api-key"] == SECRET
            assert SECRET not in request.request_key()
        with pytest.raises(ConfigurationError):
            a.build_events_request("../soccer_epl")

    def test_events_payload_parses_as_fixtures(self) -> None:
        listed = event()
        del listed["bookmakers"]
        report = adapter().parse_fixtures(body(listed), fetched_at_utc=FETCHED)
        assert report.rejected == ()
        assert report.records[0].source_event_id == "e912304de2b2ce35b473ce2ecd3d1502"
        assert report.records[0].home_alias == "Arsenal"

    def test_empty_key_rejected_and_repr_redacted(self) -> None:
        with pytest.raises(ConfigurationError):
            TheOddsApiAdapter(api_key=" ")
        assert SECRET not in repr(adapter())


class TestResponses:
    def test_parse_all_markets_in_canonical_order(self) -> None:
        report = adapter().parse_odds(body(event()), fetched_at_utc=FETCHED)
        assert report.rejected == ()
        by_kind = {r.market.kind: r for r in report.records}
        assert by_kind[MarketKind.ONE_X_TWO].odds == (2.0, 3.4, 3.9)  # casa, empate, fora
        assert by_kind[MarketKind.OVER_UNDER].market.line == 2.5
        assert by_kind[MarketKind.OVER_UNDER].odds == (1.9, 1.95)
        assert by_kind[MarketKind.ASIAN_HANDICAP].market.line == -0.5
        assert by_kind[MarketKind.ASIAN_HANDICAP].odds == (1.93, 1.97)
        h2h = by_kind[MarketKind.ONE_X_TWO]
        assert h2h.fixture.kickoff_utc == datetime(2026, 3, 1, 15, 0, tzinfo=UTC)
        assert h2h.fixture.source_event_id == "e912304de2b2ce35b473ce2ecd3d1502"
        assert h2h.source_ts_utc == datetime(2026, 3, 1, 11, 59, 30, tzinfo=UTC)
        assert h2h.effective_ts_utc == FETCHED
        assert h2h.flags == ()

    def test_source_clock_ahead_is_flagged(self) -> None:
        report = adapter().parse_odds(body(event()), fetched_at_utc=FETCHED)
        spreads = next(r for r in report.records if r.market.kind is MarketKind.ASIAN_HANDICAP)
        assert spreads.effective_ts_utc == FETCHED + timedelta(seconds=5)
        assert spreads.flags == (QualityFlag.CLOCK_SKEW,)

    def test_incoherent_markets_are_rejected_not_guessed(self) -> None:
        bad = event(
            bookmakers=[
                {
                    "key": "pinnacle",
                    "last_update": "2026-03-01T11:58:00Z",
                    "markets": [
                        {"key": "h2h", "outcomes": [{"name": "Arsenal", "price": 2.0}]},
                        {
                            "key": "spreads",
                            "outcomes": [
                                {"name": "Arsenal", "price": 1.9, "point": -0.5},
                                {"name": "Chelsea", "price": 1.9, "point": 0.25},
                            ],
                        },
                        {
                            "key": "totals",
                            "outcomes": [
                                {"name": "Over", "price": 1.9, "point": 2.5},
                                {"name": "Under", "price": 1.9, "point": 3.5},
                            ],
                        },
                        {"key": "h2h_lay", "outcomes": []},
                    ],
                }
            ]
        )
        report = adapter().parse_odds(body(bad), fetched_at_utc=FETCHED)
        assert report.records == ()
        assert len(report.rejected) == 3
        assert report.skipped == 1

    def test_invalid_event_rejected_others_kept(self) -> None:
        broken = event(commence_time="2026-03-01T15:00:00")  # sem fuso: recusado
        report = adapter().parse_odds(body(broken, event(id="ok")), fetched_at_utc=FETCHED)
        assert len(report.rejected) == 1
        assert {r.fixture.source_event_id for r in report.records} == {"ok"}

    def test_parse_fixtures(self) -> None:
        report = adapter().parse_fixtures(body(event(), event(id="x2")), fetched_at_utc=FETCHED)
        assert [f.source_event_id for f in report.records] == [
            "e912304de2b2ce35b473ce2ecd3d1502",
            "x2",
        ]

    @pytest.mark.parametrize("payload", [b"not json", b'{"message": "x"}'])
    def test_unreadable_payload(self, payload: bytes) -> None:
        with pytest.raises(SourcePayloadError):
            adapter().parse_odds(payload, fetched_at_utc=FETCHED)

    def test_classification_and_quota_headers(self) -> None:
        a = adapter()
        assert a.classify(HttpResponse(200, b"[]")).kind is ResponseKind.OK
        assert a.classify(HttpResponse(429, b"{}")).kind is ResponseKind.RATE_LIMITED
        exhausted = HttpResponse(401, b'{"error_code": "OUT_OF_USAGE_CREDITS"}')
        assert a.classify(exhausted).kind is ResponseKind.QUOTA_EXHAUSTED
        zero = HttpResponse(429, b"{}", (("x-requests-remaining", "0"),))
        assert a.classify(zero).kind is ResponseKind.QUOTA_EXHAUSTED
        assert a.classify(HttpResponse(422, b"{}")).kind is ResponseKind.CLIENT_ERROR
        assert a.classify(HttpResponse(500, b"")).kind is ResponseKind.SERVER_ERROR
        observed = a.quota_observation(
            HttpResponse(
                200,
                b"[]",
                (
                    ("x-requests-remaining", "480"),
                    ("x-requests-used", "20"),
                    ("x-requests-last", "2"),
                ),
            )
        )
        assert observed is not None
        assert (observed.remaining, observed.used, observed.last_cost) == (480, 20, 2)
        assert a.quota_observation(HttpResponse(200, b"[]")) is None
        garbage = a.quota_observation(HttpResponse(200, b"[]", (("x-requests-used", "abc"),)))
        assert garbage is None
