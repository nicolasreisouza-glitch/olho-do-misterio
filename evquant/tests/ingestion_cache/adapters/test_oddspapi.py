"""Adaptador OddsPapi v4: respostas na forma documentada (odds, markets, account)."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest

from evquant.core_contracts.errors import ConfigurationError, SourcePayloadError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import MarketKind
from evquant.ingestion_cache.adapters.oddspapi import (
    DEFAULT_CATALOG,
    MarketSpec,
    OddsPapiAdapter,
    parse_market_catalog,
)
from evquant.ingestion_cache.ports import HttpResponse, OddsQuery, ResponseKind

FETCHED = datetime(2026, 4, 13, 12, 0, tzinfo=UTC)
SECRET = "op-secret-key"
CATALOG = [
    {
        "marketId": 101,
        "marketName": "Full Time Result",
        "marketType": "1x2",
        "period": "fulltime",
        "handicap": 0,
        "playerProp": False,
        "outcomes": [
            {"outcomeId": 101, "outcomeName": "1"},
            {"outcomeId": 102, "outcomeName": "X"},
            {"outcomeId": 103, "outcomeName": "2"},
        ],
    },
    {
        "marketId": 1012,
        "marketName": "Over/Under 3.5",
        "marketType": "totals",
        "period": "fulltime",
        "handicap": 3.5,
        "playerProp": False,
        "outcomes": [
            {"outcomeId": 1012, "outcomeName": "Over"},
            {"outcomeId": 1013, "outcomeName": "Under"},
        ],
    },
    {
        "marketId": 104,
        "marketName": "1st Half Result",
        "marketType": "1x2",
        "period": "p1",
        "handicap": 0,
        "playerProp": False,
        "outcomes": [
            {"outcomeId": 104, "outcomeName": "1"},
            {"outcomeId": 105, "outcomeName": "X"},
            {"outcomeId": 106, "outcomeName": "2"},
        ],
    },
    {
        "marketId": 1024,
        "marketName": "Spread",
        "marketType": "spreads",
        "period": "fulltime",
        "handicap": -0.5,
        "playerProp": False,
        "outcomes": [
            {"outcomeId": 1024, "outcomeName": "1"},
            {"outcomeId": 1025, "outcomeName": "2"},
        ],
    },
]


def player(price: float, changed: str, *, active: bool = True) -> dict[str, object]:
    return {
        "active": active,
        "betslip": None,
        "bookmakerOutcomeId": "x",
        "bookmakerChangedAt": changed,
        "changedAt": changed,
        "limit": 20000,
        "playerName": None,
        "price": price,
        "priceAmerican": "100",
        "priceFractional": "1/1",
        "mainLine": True,
        "exchangeMeta": None,
    }


def outcomes(*items: tuple[str, float, str]) -> dict[str, object]:
    return {oid: {"players": {"0": player(price, changed)}} for oid, price, changed in items}


def fixture(**over: object) -> dict[str, object]:
    data: dict[str, object] = {
        "fixtureId": "id1000001761301153",
        "participant1Id": 35,
        "participant2Id": 34,
        "sportId": 10,
        "tournamentId": 17,
        "seasonId": 130281,
        "statusId": 0,
        "hasOdds": True,
        "startTime": "2026-04-13T19:00:00.000Z",
        "trueStartTime": None,
        "trueEndTime": None,
        "updatedAt": "2026-04-06T23:17:08.202Z",
        "bookmakerOdds": {
            "pinnacle+30": {
                "bookmakerIsActive": True,
                "bookmakerFixtureId": "1626291706",
                "fixturePath": "https://example.invalid/e/1626291706",
                "suspended": False,
                "markets": {
                    "101": {
                        "bookmakerMarketId": "line/1",
                        "marketActive": True,
                        "outcomes": outcomes(
                            ("101", 2.05, "2026-04-13T09:20:00.000Z"),
                            ("102", 3.6, "2026-04-13T09:24:47.424Z"),
                            ("103", 3.7, "2026-04-13T08:00:00.000Z"),
                        ),
                    },
                    "1012": {
                        "bookmakerMarketId": "line/2",
                        "marketActive": True,
                        "outcomes": outcomes(
                            ("1012", 2.71, "2026-04-13T09:24:47.424Z"),
                            ("1013", 1.497, "2026-04-13T09:11:05.099Z"),
                        ),
                    },
                    "1024": {
                        "bookmakerMarketId": "line/3",
                        "marketActive": True,
                        "outcomes": outcomes(
                            ("1024", 1.9, "2026-04-13T09:00:00.000Z"),
                            ("1025", 1.95, "2026-04-13T09:00:00.000Z"),
                        ),
                    },
                },
            }
        },
    }
    data.update(over)
    return data


def full_adapter() -> OddsPapiAdapter:
    return OddsPapiAdapter(
        api_key=SECRET, catalog=parse_market_catalog(json.dumps(CATALOG).encode())
    )


class TestCatalog:
    def test_only_fulltime_1x2_and_totals_are_kept(self) -> None:
        catalog = parse_market_catalog(json.dumps(CATALOG).encode())
        assert catalog == {
            "101": MarketSpec("101", MarketKind.ONE_X_TWO, None, ("101", "102", "103")),
            "1012": MarketSpec("1012", MarketKind.OVER_UNDER, 3.5, ("1012", "1013")),
        }

    def test_default_catalog_is_market_101(self) -> None:
        assert set(DEFAULT_CATALOG) == {"101"}

    @pytest.mark.parametrize("payload", [b"{}", b"nope", json.dumps([{"marketId": 1}]).encode()])
    def test_unreadable_catalog(self, payload: bytes) -> None:
        with pytest.raises(SourcePayloadError):
            parse_market_catalog(payload)

    def test_incoherent_catalog_rejected(self) -> None:
        spec = MarketSpec("101", MarketKind.ONE_X_TWO, None, ("101", "102", "103"))
        with pytest.raises(ConfigurationError, match="incoerente"):
            OddsPapiAdapter(api_key=SECRET, catalog={"999": spec})


class TestRequests:
    def test_odds_by_tournaments(self) -> None:
        a = OddsPapiAdapter(api_key=SECRET)
        request = a.build_odds_request(
            OddsQuery(competition_aliases=("17", "8"), book_aliases=("pinnacle+30",))
        )
        assert request.url == "https://api.oddspapi.io/v4/odds-by-tournaments"
        assert request.request_key() == (
            "https://api.oddspapi.io/v4/odds-by-tournaments"
            "?bookmaker=pinnacle%2B30&tournamentIds=17%2C8"
        )
        assert "apiKey=op-secret-key" in request.full_url()
        assert SECRET not in repr(request)
        assert SECRET not in repr(a)
        assert a.request_cost(request) == 1

    def test_unmetered_endpoints(self) -> None:
        a = OddsPapiAdapter(api_key=SECRET)
        assert a.request_cost(a.build_account_request()) == 0
        assert a.request_cost(a.build_markets_request()) == 1
        assert a.build_markets_request().request_key() == "https://api.oddspapi.io/v4/markets"

    @pytest.mark.parametrize(
        "query",
        [
            OddsQuery((), book_aliases=("pinnacle+30",)),
            OddsQuery(("1", "2", "3", "4", "5", "6"), book_aliases=("pinnacle+30",)),
            OddsQuery(("17", "17"), book_aliases=("pinnacle+30",)),
            OddsQuery(("x",), book_aliases=("pinnacle+30",)),
            OddsQuery(("17",)),
            OddsQuery(("17",), book_aliases=("a", "b")),
            OddsQuery(("17",), book_aliases=("pinnacle+30",), regions=("eu",)),
            OddsQuery(("17",), book_aliases=("pinnacle+30",), commence_from_utc=FETCHED),
        ],
    )
    def test_invalid_queries(self, query: OddsQuery) -> None:
        with pytest.raises(ConfigurationError):
            OddsPapiAdapter(api_key=SECRET).build_odds_request(query)


class TestOdds:
    def test_parse_list_response(self) -> None:
        report = full_adapter().parse_odds(json.dumps([fixture()]).encode(), fetched_at_utc=FETCHED)
        assert report.rejected == ()
        assert report.skipped == 1  # spreads: convenção de sinal por confirmar
        by_kind = {r.market.kind: r for r in report.records}
        x12 = by_kind[MarketKind.ONE_X_TWO]
        assert x12.odds == (2.05, 3.6, 3.7)
        assert x12.book_alias == "pinnacle+30"
        assert (x12.fixture.competition_alias, x12.fixture.home_alias, x12.fixture.away_alias) == (
            "17",
            "35",
            "34",
        )
        assert x12.fixture.kickoff_utc == datetime(2026, 4, 13, 19, 0, tzinfo=UTC)
        assert x12.source_ts_utc == datetime(2026, 4, 13, 9, 24, 47, 424000, tzinfo=UTC)
        assert x12.effective_ts_utc == FETCHED
        ou = by_kind[MarketKind.OVER_UNDER]
        assert (ou.market.line, ou.odds) == (3.5, (2.71, 1.497))

    def test_single_object_response(self) -> None:
        report = OddsPapiAdapter(api_key=SECRET).parse_odds(
            json.dumps(fixture()).encode(), fetched_at_utc=FETCHED
        )
        assert [r.market.kind for r in report.records] == [MarketKind.ONE_X_TWO]

    def test_inactive_prices_and_markets_are_never_used(self) -> None:
        data = fixture()
        books = data["bookmakerOdds"]
        assert isinstance(books, dict)
        market = books["pinnacle+30"]["markets"]["101"]
        market["outcomes"]["102"]["players"]["0"]["active"] = False
        books["pinnacle+30"]["markets"]["1012"]["marketActive"] = False
        report = full_adapter().parse_odds(json.dumps([data]).encode(), fetched_at_utc=FETCHED)
        assert report.records == ()
        assert report.rejected == ()
        assert report.skipped == 3

    def test_suspended_book_skipped_and_inactive_book_flagged(self) -> None:
        suspended = fixture()
        inactive = fixture(fixtureId="id2")
        for data, field, value in (
            (suspended, "suspended", True),
            (inactive, "bookmakerIsActive", False),
        ):
            books = data["bookmakerOdds"]
            assert isinstance(books, dict)
            books["pinnacle+30"][field] = value
        report = full_adapter().parse_odds(
            json.dumps([suspended, inactive]).encode(), fetched_at_utc=FETCHED
        )
        assert {r.fixture.source_event_id for r in report.records} == {"id2"}
        assert all(QualityFlag.PROVIDER_STALE in r.flags for r in report.records)

    def test_missing_outcome_rejected(self) -> None:
        data = fixture()
        books = data["bookmakerOdds"]
        assert isinstance(books, dict)
        del books["pinnacle+30"]["markets"]["101"]["outcomes"]["103"]
        report = OddsPapiAdapter(api_key=SECRET).parse_odds(
            json.dumps([data]).encode(), fetched_at_utc=FETCHED
        )
        assert report.records == ()
        assert [r.reason for r in report.rejected] == ["resultado 103 em falta"]

    def test_non_soccer_live_and_invalid_fixtures(self) -> None:
        payload = [
            fixture(fixtureId="basket", sportId=11),
            fixture(fixtureId="live", statusId=1),
            fixture(fixtureId="naive", startTime="2026-04-13T19:00:00"),
            fixture(fixtureId="good"),
        ]
        report = OddsPapiAdapter(api_key=SECRET).parse_odds(
            json.dumps(payload).encode(), fetched_at_utc=FETCHED
        )
        assert {r.fixture.source_event_id for r in report.records} == {"good"}
        assert len(report.rejected) == 1
        assert report.skipped >= 2

    def test_parse_fixtures(self) -> None:
        report = OddsPapiAdapter(api_key=SECRET).parse_fixtures(
            json.dumps([fixture()]).encode(), fetched_at_utc=FETCHED
        )
        assert [f.source_event_id for f in report.records] == ["id1000001761301153"]


class TestAccountAndErrors:
    def test_account_quota(self) -> None:
        account = {
            "api_key": SECRET,
            "current_subscription_id": "sub-1",
            "subscriptions": [
                {
                    "subscription_id": "sub-0",
                    "is_active": False,
                    "request_limit": 9,
                    "request_count": 9,
                },
                {
                    "subscription_id": "sub-1",
                    "is_active": True,
                    "request_limit": 500,
                    "request_count": 100,
                },
            ],
        }
        observed = OddsPapiAdapter(api_key=SECRET).parse_account(json.dumps(account).encode())
        assert (observed.limit, observed.used, observed.remaining) == (500, 100, 400)

    def test_account_without_single_active_subscription(self) -> None:
        account = {"subscriptions": [{"subscription_id": "a", "is_active": False}]}
        with pytest.raises(SourcePayloadError, match="subscrição"):
            OddsPapiAdapter(api_key=SECRET).parse_account(json.dumps(account).encode())

    def test_error_classification(self) -> None:
        a = OddsPapiAdapter(api_key=SECRET)
        rate = HttpResponse(
            429,
            json.dumps(
                {
                    "error": {
                        "message": "x",
                        "code": "RATE_LIMITED",
                        "retryAfter": "0.42 seconds",
                        "retryMs": 420,
                    }
                }
            ).encode(),
        )
        verdict = a.classify(rate)
        assert verdict.kind is ResponseKind.RATE_LIMITED
        assert verdict.retry_after_s == pytest.approx(0.42)
        quota = HttpResponse(
            429,
            json.dumps(
                {"error": {"message": "Request limit exceeded", "code": "REQUEST_LIMIT_EXCEEDED"}}
            ).encode(),
        )
        assert a.classify(quota).kind is ResponseKind.QUOTA_EXHAUSTED
        assert a.classify(HttpResponse(429, b"<html>")).kind is ResponseKind.RATE_LIMITED
        assert a.classify(HttpResponse(403, b"{}")).kind is ResponseKind.CLIENT_ERROR
        assert a.classify(HttpResponse(503, b"")).kind is ResponseKind.SERVER_ERROR
        assert a.classify(HttpResponse(200, b"[]")).kind is ResponseKind.OK
        assert a.quota_observation(HttpResponse(200, b"[]")) is None
