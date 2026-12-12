"""API da Mesa: feed validado, execuções causais/idempotentes e app servida na mesma origem."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import uvicorn
from fastapi.testclient import TestClient

from evquant.core_contracts.hashing import config_hash
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import (
    FeedMarket,
    FeedMatch,
    FeedQuote,
    MarketKind,
    MesaFeed,
    ProbabilitySource,
)
from evquant.ingestion_cache.clock import ManualClock
from evquant.modeling_calibration.devig import devig
from evquant.presentation_alerts.api import (
    ExecutionIn,
    ExecutionLog,
    create_app,
    file_feed_source,
    file_status_source,
    main,
)
from evquant.presentation_alerts.feed import feed_to_json
from evquant.presentation_alerts.status import (
    KeyStatus,
    MesaStatus,
    QuotaStatus,
    read_status_json,
    status_to_json,
)

ROOT = Path(__file__).resolve().parents[2]
GENERATED = datetime(2026, 1, 7, 19, 0, tzinfo=UTC)
NOW = datetime(2026, 1, 7, 19, 5, tzinfo=UTC)
PROXY = datetime(2026, 1, 7, 18, 30, tzinfo=UTC)


def quote(book: str, odds: tuple[float, ...]) -> FeedQuote:
    return FeedQuote(
        book=book,
        odds=odds,
        fetched_at_utc=datetime(2026, 12, 10, 9, 0, tzinfo=UTC),
        effective_ts_utc=PROXY,
        flags=(QualityFlag.BACKFILL_PROXY_TS,),
    )


def market(kind: MarketKind, line: float | None, sharp: tuple[float, ...]) -> FeedMarket:
    fair = tuple(float(p) for p in devig(list(sharp)).probabilities)
    outcomes = ("home", "draw", "away") if kind is MarketKind.ONE_X_TWO else ("home", "away")
    return FeedMarket(
        market=kind,
        line=line,
        outcomes=outcomes,
        sharp=quote("pinnacle", sharp),
        targets=(quote("bet365", tuple(round(o * 0.98, 2) for o in sharp)),),
        devig_method="shin" if len(sharp) == 3 else "power",
        p_market_fair=fair,
        p_used=fair,
        p_source=ProbabilitySource.MARKET_FAIR,
        flags=(QualityFlag.MODEL_MISSING,),
    )


# Odds reais de Bournemouth–Tottenham (E0 2025/26, 07/01/2026 19:30 UTC).
MATCH = FeedMatch(
    match_id="eng.premier_league:2026-01-07:eng.bournemouth:eng.tottenham_hotspur",
    competition="eng.premier_league",
    home="Bournemouth",
    away="Tottenham",
    kickoff_utc=datetime(2026, 1, 7, 19, 30, tzinfo=UTC),
    markets=(
        market(MarketKind.ONE_X_TWO, None, (2.14, 3.72, 3.36)),
        market(MarketKind.ASIAN_HANDICAP, -0.25, (1.87, 2.04)),
    ),
)
FEED = MesaFeed(
    generated_at_utc=GENERATED,
    model_version="market-fair/1",
    config_hash=config_hash({"teste": "api"}),
    matches=(MATCH,),
)


@pytest.fixture
def feed_file(tmp_path: Path) -> Path:
    path = tmp_path / "feed.json"
    path.write_text(feed_to_json(FEED), encoding="utf-8")
    return path


@pytest.fixture
def log(tmp_path: Path) -> Iterator[ExecutionLog]:
    db = ExecutionLog(tmp_path / "mesa.sqlite")
    try:
        yield db
    finally:
        db.close()


@pytest.fixture
def client(feed_file: Path, log: ExecutionLog) -> TestClient:
    app = create_app(
        feed_source=file_feed_source(feed_file),
        log=log,
        clock=ManualClock(NOW),
        app_dir=ROOT / "app",
    )
    return TestClient(app)


def body(**over: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "execution_id": "mesa-1",
        "feed_config_hash": FEED.config_hash,
        "feed_generated_at_utc": "2026-01-07T19:00:00.000000Z",
        "match_id": MATCH.match_id,
        "market": "1X2",
        "line": None,
        "outcome_index": 0,
        "book": "bet365",
        "odds_exec": 2.1,
        "stake_eur": 12.5,
        "stake_pct": 0.0125,
        "p_used": MATCH.markets[0].p_used[0],
        "p_source": "market_fair",
        "t_decision_utc": "2026-01-07T19:02:00Z",
        "t_execution_utc": "2026-01-07T19:03:00Z",
        "kickoff_utc": "2026-01-07T19:30:00Z",
    }
    data.update(over)
    return data


class TestFeed:
    def test_serves_canonical_feed(self, client: TestClient) -> None:
        r = client.get("/v1/feed")
        assert r.status_code == 200
        assert r.text == feed_to_json(FEED)
        assert r.headers["content-type"].startswith("application/json")
        assert r.headers["x-content-type-options"] == "nosniff"
        assert r.headers["cache-control"] == "no-store"

    def test_missing_or_broken_feed_is_503(self, client: TestClient, feed_file: Path) -> None:
        feed_file.unlink()
        assert client.get("/v1/feed").status_code == 503
        feed_file.write_text("{}", encoding="utf-8")
        assert client.get("/v1/feed").status_code == 503

    def test_look_ahead_feed_never_served(self, client: TestClient, feed_file: Path) -> None:
        text = feed_to_json(FEED).replace(
            '"generated_at_utc":"2026-01-07T19:00:00.000000Z"',
            '"generated_at_utc":"2026-01-07T18:00:00.000000Z"',
        )
        feed_file.write_text(text, encoding="utf-8")
        r = client.get("/v1/feed")
        assert r.status_code == 503
        assert "look-ahead" in r.json()["detail"]


class TestExecutions:
    def test_record_then_duplicate_then_conflict(
        self, client: TestClient, log: ExecutionLog
    ) -> None:
        first = client.post("/v1/executions", json=body())
        assert first.status_code == 201
        assert first.json()["status"] == "recorded"
        assert first.json()["flags"] == []
        assert first.json()["received_at_utc"] == "2026-01-07T19:05:00.000000Z"
        again = client.post("/v1/executions", json=body())
        assert again.status_code == 200
        assert again.json()["status"] == "duplicate"
        conflict = client.post("/v1/executions", json=body(odds_exec=2.2))
        assert conflict.status_code == 409
        assert log.count() == 1

    def test_client_clock_skew(self, client: TestClient) -> None:
        ahead = client.post(
            "/v1/executions",
            json=body(t_execution_utc="2026-01-07T19:06:00Z", execution_id="s1"),
        )
        assert ahead.status_code == 201
        assert ahead.json()["flags"] == ["clock_skew"]
        too_far = client.post(
            "/v1/executions",
            json=body(t_execution_utc="2026-01-07T19:07:01Z", execution_id="s2"),
        )
        assert too_far.status_code == 422

    @pytest.mark.parametrize(
        "over",
        [
            {"t_execution_utc": "2026-01-07T19:30:00Z", "kickoff_utc": "2026-01-07T19:30:00Z"},
            {"t_execution_utc": "2026-01-07T19:01:00Z"},
            {"feed_generated_at_utc": "2026-01-07T19:02:30Z"},
        ],
    )
    def test_causality_violations_are_422(
        self, client: TestClient, over: dict[str, Any], log: ExecutionLog
    ) -> None:
        r = client.post("/v1/executions", json=body(**over))
        assert r.status_code == 422
        assert log.count() == 0

    @pytest.mark.parametrize(
        ("over", "status"),
        [
            ({"match_id": "eng.premier_league:2026-01-07:eng.x:eng.y"}, 409),
            ({"market": "AH", "line": -1.5}, 409),
            ({"kickoff_utc": "2026-01-07T20:00:00Z"}, 422),
            ({"outcome_index": 3}, 422),
            ({"extra": 1}, 422),
            ({"t_decision_utc": "2026-01-07T19:02:00"}, 422),
            ({"odds_exec": 1.0}, 422),
            ({"outcome_index": True}, 422),
            ({"execution_id": "tem espaço"}, 422),
            ({"stake_pct": 1.5}, 422),
        ],
    )
    def test_rejected_bodies(
        self, client: TestClient, over: dict[str, Any], status: int, log: ExecutionLog
    ) -> None:
        assert client.post("/v1/executions", json=body(**over)).status_code == status
        assert log.count() == 0

    def test_feed_unavailable_on_post(self, client: TestClient, feed_file: Path) -> None:
        feed_file.unlink()
        assert client.post("/v1/executions", json=body()).status_code == 503


class TestStaticApp:
    def test_index_and_core(self, client: TestClient) -> None:
        index = client.get("/")
        assert index.status_code == 200
        assert "Mesa de valor +EV" in index.text
        assert index.headers["content-type"].startswith("text/html")
        js = client.get("/quant.js")
        assert js.status_code == 200
        assert "sizeNewBet" in js.text

    def test_examples_and_closed_list(self, client: TestClient) -> None:
        assert client.get("/examples/mesa-feed-exemplo.json").status_code == 200
        csv = client.get("/examples/mesa-feed-exemplo.csv")
        assert csv.status_code == 200
        assert csv.headers["content-type"].startswith("text/csv")
        for path in ("/make_fixtures.py", "/examples/..%2Fquant.js", "/examples/nada.json"):
            assert client.get(path).status_code == 404


class TestExecutionLog:
    def test_append_only(self, tmp_path: Path, log: ExecutionLog) -> None:
        log.record(ExecutionIn.model_validate(body()), received_at_utc="x", flags=())
        raw = sqlite3.connect(str(tmp_path / "mesa.sqlite"))
        try:
            with pytest.raises(sqlite3.DatabaseError, match="append-only"):
                raw.execute("UPDATE executions SET flags = 'x'")
            with pytest.raises(sqlite3.DatabaseError, match="append-only"):
                raw.execute("DELETE FROM executions")
        finally:
            raw.close()

    def test_in_memory_and_bad_skew(self, feed_file: Path) -> None:
        mem = ExecutionLog(":memory:")
        try:
            assert mem.count() == 0
            with pytest.raises(ValueError, match="max_client_skew"):
                create_app(
                    feed_source=file_feed_source(feed_file),
                    log=mem,
                    clock=ManualClock(NOW),
                    app_dir=ROOT / "app",
                    max_client_skew=timedelta(seconds=-1),
                )
        finally:
            mem.close()


def test_main_wires_uvicorn(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, feed_file: Path
) -> None:
    seen: dict[str, Any] = {}

    def fake_run(app: object, *, host: str, port: int) -> None:
        seen.update(app=app, host=host, port=port)

    monkeypatch.setattr(uvicorn, "run", fake_run)
    assert main(["--feed", str(feed_file), "--db", str(tmp_path / "m.sqlite")]) == 0
    assert (seen["host"], seen["port"]) == ("127.0.0.1", 8000)


STATUS = MesaStatus(
    generated_at_utc=NOW,
    keys=(
        KeyStatus(name="THE_ODDS_API_KEY", configured=True, required=True),
        KeyStatus(name="API_FOOTBALL_KEY", configured=False, required=False),
    ),
    quotas=(
        QuotaStatus(
            source="the_odds_api",
            used=40,
            limit=500,
            remaining=460,
            period="month",
            circuit="closed",
        ),
    ),
    last_cycle_utc=NOW - timedelta(minutes=10),
    cycle_counts={"stored": 3},
    feed_generated_at_utc=GENERATED,
    feed_matches=1,
    feed_synthetic=False,
    provisional_teams=("Brighton and Hove Albion",),
)


class TestStatus:
    def _client(self, feed_file: Path, log: ExecutionLog, path: Path | None) -> TestClient:
        return TestClient(
            create_app(
                feed_source=file_feed_source(feed_file),
                log=log,
                clock=ManualClock(NOW),
                app_dir=ROOT / "app",
                status_source=file_status_source(path),
            )
        )

    def test_serves_status_without_secrets(
        self, tmp_path: Path, feed_file: Path, log: ExecutionLog
    ) -> None:
        path = tmp_path / "mesa-status.json"
        path.write_text(status_to_json(STATUS), encoding="utf-8")
        r = self._client(feed_file, log, path).get("/v1/status")
        assert r.status_code == 200
        assert r.headers["cache-control"] == "no-store"
        data = r.json()
        assert data["schema_version"] == "mesa-status/1"
        assert data["quotas"][0]["remaining"] == 460
        assert data["quotas"][0]["period"] == "month"
        assert {k["name"]: k["configured"] for k in data["keys"]} == {
            "THE_ODDS_API_KEY": True,
            "API_FOOTBALL_KEY": False,
        }
        assert read_status_json(r.content) == STATUS

    def test_missing_and_invalid(self, tmp_path: Path, feed_file: Path, log: ExecutionLog) -> None:
        path = tmp_path / "mesa-status.json"
        assert self._client(feed_file, log, path).get("/v1/status").status_code == 404
        assert self._client(feed_file, log, None).get("/v1/status").status_code == 404
        path.write_text('{"schema_version": "mesa-status/1", "keys": "x"}', encoding="utf-8")
        assert self._client(feed_file, log, path).get("/v1/status").status_code == 503

    def test_contract_checks(self) -> None:
        with pytest.raises(ValueError, match="remaining"):
            QuotaStatus(source="x", used=0, limit=10, remaining=11, period="day")
        with pytest.raises(ValueError, match="vão juntos"):
            MesaStatus(generated_at_utc=NOW, keys=(), quotas=(), feed_matches=3)
        with pytest.raises(ValueError, match="último ciclo"):
            MesaStatus(generated_at_utc=NOW, keys=(), quotas=(), last_cycle_utc=NOW + timedelta(1))
