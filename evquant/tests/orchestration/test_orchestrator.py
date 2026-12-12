"""Orquestrador ponta a ponta sem rede: APIs falsas, relógio manual, SQLite real e feed v3."""

from __future__ import annotations

import io
import json
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml

from evquant.core_contracts.errors import SourceUnavailableError
from evquant.ingestion_cache.adapters.the_odds_api import SOURCE_ID as THE_ODDS_API
from evquant.ingestion_cache.clock import ManualClock
from evquant.ingestion_cache.collection_plan import OddsSkip
from evquant.ingestion_cache.ports import HttpRequest, HttpResponse
from evquant.ingestion_cache.quota import QuotaConfig, QuotaPeriod, SqliteQuotaLedger
from evquant.ingestion_cache.sqlite_store import SqliteStore
from evquant.normalization_alignment.canonical_ids import AliasTable, EntityKind
from evquant.orchestration.aliases import (
    apply_suggestions,
    load_alias_config,
    missing_team_aliases,
)
from evquant.orchestration.cli import Runtime, feed_due, main, set_env_value
from evquant.orchestration.collector import Collector, CycleReport
from evquant.orchestration.live_feed import build_live_feed, gather_inputs, write_feed
from evquant.orchestration.lock import LockBusyError, RunLock
from evquant.orchestration.settings import (
    OrchestratorSettings,
    Secrets,
    load_orchestrator_settings,
)
from evquant.orchestration.sources import build_sources
from evquant.presentation_alerts.feed import read_feed_json
from evquant.presentation_alerts.status import read_status_json

ROOT = Path(__file__).resolve().parents[2]
ALIASES = ROOT / "config" / "aliases.example.yaml"
NOW = datetime(2026, 12, 12, 10, 0, tzinfo=UTC)
ARS_CHE = NOW + timedelta(hours=5)
LIV_BHA = NOW + timedelta(hours=26)
TOA_KEY = "toa-test-key"
APIF_KEY = "apif-test-key"
SECRETS = Secrets(the_odds_api_key=TOA_KEY, api_football_key=None)

# Colunas reais do Football-Data (ver tests/ingestion_cache/adapters/test_football_data_csv.py).
FD_HEADER = (
    "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,PSH,PSD,PSA,P>2.5,P<2.5,AHh,PAHH,PAHA,"
    "PSCH,PSCD,PSCA,PC>2.5,PC<2.5,AHCh,PCAHH,PCAHA,B365H,B365D,B365A"
)
FD_2627 = (
    "E0,22/08/2026,15:00,Arsenal,Liverpool,2,1,2.3,3.4,3.1,1.8,2.05,-0.25,2.0,1.9,"
    "2.25,3.45,3.2,1.85,2.0,-0.25,1.98,1.92,2.25,3.4,3.1",
    "E0,29/08/2026,15:00,Chelsea,Arsenal,1,1,2.9,3.3,2.5,1.9,1.95,0,1.95,1.95,"
    "2.95,3.3,2.45,1.92,1.96,0,1.96,1.94,2.9,3.25,2.45",
    # jogo futuro listado no CSV: nunca entra (kickoff > t de decisão)
    "E0,13/12/2026,12:00,Liverpool,Brighton,,,1.5,4.4,6.5,1.6,2.4,-1,1.9,2.0,,,,,,,,,1.5,4.33,6.5",
)
FD_2526 = (
    "E0,15/08/2025,20:00,Liverpool,Bournemouth,4,2,1.28,6.56,9.07,1.37,3.26,-1.5,1.9,2.03,"
    "1.29,6.55,9.75,1.41,2.95,-1.75,2.07,1.85,1.3,6,8.5",
)


def csv_body(rows: tuple[str, ...]) -> bytes:
    return ("\r\n".join([FD_HEADER, *rows]) + "\r\n").encode("utf-8")


def iso(value: datetime) -> str:
    return value.strftime("%Y-%m-%dT%H:%M:%SZ")


def toa_event(eid: str, home: str, away: str, kickoff: datetime) -> dict[str, Any]:
    return {
        "id": eid,
        "sport_key": "soccer_epl",
        "sport_title": "EPL",
        "commence_time": iso(kickoff),
        "home_team": home,
        "away_team": away,
    }


@dataclass
class FakeApis:
    """Simula as três fontes (formas documentadas) e o contador de créditos da The Odds API."""

    clock: ManualClock
    toa_used: int = 0
    kickoffs: dict[str, datetime] = field(
        default_factory=lambda: {"e-ars-che": ARS_CHE, "e-liv-bha": LIV_BHA}
    )
    apif_body: bytes | None = None
    down: bool = False
    calls: list[HttpRequest] = field(default_factory=list)

    def _events(self, with_odds: bool) -> list[dict[str, Any]]:
        out = []
        for eid, (home, away) in (
            ("e-ars-che", ("Arsenal", "Chelsea")),
            ("e-liv-bha", ("Liverpool", "Brighton and Hove Albion")),
        ):
            event = toa_event(eid, home, away, self.kickoffs[eid])
            if with_odds:
                stamp = iso(self.clock.now_utc() - timedelta(minutes=1))
                event["bookmakers"] = [
                    {
                        "key": book,
                        "title": book,
                        "last_update": stamp,
                        "markets": [
                            {
                                "key": "h2h",
                                "last_update": stamp,
                                "outcomes": [
                                    {"name": home, "price": 2.0 + bump},
                                    {"name": "Draw", "price": 3.5 + bump},
                                    {"name": away, "price": 3.9 + bump},
                                ],
                            }
                        ],
                    }
                    for book, bump in (("pinnacle", 0.0), ("betclic_fr", 0.15))
                ]
            out.append(event)
        return out

    def send(self, request: HttpRequest, *, timeout_s: float) -> HttpResponse:
        self.calls.append(request)
        self.clock.advance(timedelta(milliseconds=200))
        if self.down:
            raise SourceUnavailableError("rede em baixo (teste)")
        url = request.url
        if url.startswith("https://api.the-odds-api.com/"):
            assert dict(request.headers)["x-api-key"] == TOA_KEY
            if url.endswith("/v4/sports/"):
                body: Any = [{"key": "soccer_epl", "active": True}]
            elif url.endswith("/events/"):
                body = self._events(with_odds=False)
            else:
                assert url.endswith("/odds/")
                self.toa_used += 1
                body = self._events(with_odds=True)
            headers = (
                ("x-requests-used", str(self.toa_used)),
                ("x-requests-remaining", str(500 - self.toa_used)),
            )
            return HttpResponse(200, json.dumps(body).encode(), headers)
        if url == "https://www.football-data.co.uk/mmz4281/2627/E0.csv":
            return HttpResponse(200, csv_body(FD_2627), ())
        if url == "https://www.football-data.co.uk/mmz4281/2526/E0.csv":
            return HttpResponse(200, csv_body(FD_2526), ())
        if url.startswith("https://v3.football.api-sports.io/"):
            assert self.apif_body is not None
            headers = (
                ("x-ratelimit-requests-limit", "100"),
                ("x-ratelimit-requests-remaining", "99"),
            )
            return HttpResponse(200, self.apif_body, headers)
        return HttpResponse(404, b"not found", ())


def settings_data(tmp_path: Path, **over: Any) -> dict[str, Any]:
    data: dict[str, Any] = {
        "database": str(tmp_path / "evquant.sqlite"),
        "aliases": str(ALIASES),
        "leagues": [
            {
                "competition_id": "eng.premier_league",
                "the_odds_api": "soccer_epl",
                "football_data": "E0",
                "api_football": 39,
            }
        ],
        "the_odds_api": {"target_books": ["betclic_fr"]},
        "api_football": {"enabled": False},
        "feed": {
            "json_path": str(tmp_path / "feed.json"),
            "csv_path": str(tmp_path / "feed.csv"),
        },
        "ingestion": {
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
                {
                    "source_id": "api_football",
                    "priority": 2,
                    "bucket": {"capacity": 1, "refill_per_second": 0.1},
                    "quota": {"limit": 100, "period": "day", "reserve_high_priority": 10},
                },
            ]
        },
    }
    data.update(over)
    return data


@dataclass
class World:
    clock: ManualClock
    apis: FakeApis
    store: SqliteStore
    settings: OrchestratorSettings
    sleeps: list[float]

    def collector(self, secrets: Secrets = SECRETS) -> Collector:
        def sleep(seconds: float) -> None:
            self.sleeps.append(seconds)
            self.clock.advance(timedelta(seconds=seconds))

        return Collector(
            settings=self.settings,
            secrets=secrets,
            store=self.store,
            transport=self.apis,
            clock=self.clock,
            sleep=sleep,
        )


@pytest.fixture
def world(tmp_path: Path) -> Iterator[World]:
    clock = ManualClock(NOW)
    store = SqliteStore(tmp_path / "evquant.sqlite")
    try:
        yield World(
            clock=clock,
            apis=FakeApis(clock, toa_used=120),  # 120 créditos já gastos noutro lado
            store=store,
            settings=load_orchestrator_settings(settings_data(tmp_path)),
            sleeps=[],
        )
    finally:
        store.close()


def statuses(report: CycleReport) -> list[tuple[str, str]]:
    return [(line.label.split(" [")[0], line.status) for line in report.lines]


def toa_used(world: World) -> int:
    ledger = SqliteQuotaLedger(world.store, {THE_ODDS_API: QuotaConfig(500, QuotaPeriod.MONTH, 60)})
    return ledger.status(THE_ODDS_API, world.clock.now_utc()).used


class TestCollector:
    def test_first_cycle_probe_calendar_odds_and_csv(self, world: World) -> None:
        report = world.collector().run_cycle()
        assert statuses(report) == [
            ("sonda /sports (grátis)", "stored"),
            ("calendário soccer_epl (grátis)", "stored"),
            ("odds soccer_epl", "stored"),
            ("CSV E0 2026/27", "stored"),
            ("CSV E0 2025/26", "stored"),
        ]
        assert report.new_data
        assert report.odds_plan is not None
        assert report.odds_plan.selected[0].band.name == "media"  # próximo jogo daqui a 5 h
        assert report.notes == ()
        # 1 snapshot h2h com 2 casas = 1 crédito; a sonda trouxe os 120 gastos noutro lado
        assert world.apis.toa_used == 121
        assert toa_used(world) == 121
        # os limites locais de ritmo esperaram (relógio manual) em vez de falhar
        assert world.sleeps
        assert all(s <= 30 for s in world.sleeps)
        assert all(TOA_KEY not in r.request_key() for r in world.apis.calls)

    def test_next_cycles_respect_ttls_and_bands(self, world: World) -> None:
        collector = world.collector()
        collector.run_cycle()
        world.clock.set(NOW + timedelta(minutes=15))
        second = collector.run_cycle()
        assert statuses(second) == [("sonda /sports (grátis)", "duplicate")]
        assert not second.new_data
        assert second.odds_plan is not None
        assert [s.reason for s in second.odds_plan.skipped] == [OddsSkip.FRESH]
        # 45 min antes do jogo: banda de fecho (alta prioridade) e calendário vencido (3 h)
        world.clock.set(ARS_CHE - timedelta(minutes=45))
        third = collector.run_cycle()
        assert [s for s in statuses(third) if s[0].startswith(("odds", "calendário"))] == [
            ("calendário soccer_epl (grátis)", "duplicate"),
            ("odds soccer_epl", "stored"),
        ]
        assert third.odds_plan is not None
        assert third.odds_plan.selected[0].band.high_priority
        assert world.apis.toa_used == 122

    def test_preview_makes_no_requests(self, world: World) -> None:
        collector = world.collector()
        collector.run_cycle()
        calls = len(world.apis.calls)
        world.clock.advance(timedelta(minutes=5))
        preview = collector.preview()
        assert len(world.apis.calls) == calls
        assert preview.job_plan.selected == ()
        assert preview.quotas[THE_ODDS_API].used == 121
        assert collector.breaker_states() == {
            "the_odds_api": "closed",
            "football_data": "closed",
            "api_football": "closed",
        }

    def test_without_odds_key_only_free_csv(self, world: World) -> None:
        report = world.collector(Secrets(None, None)).run_cycle()
        assert [s[0] for s in statuses(report)] == ["CSV E0 2026/27", "CSV E0 2025/26"]
        assert any("THE_ODDS_API_KEY" in n for n in report.notes)
        assert all("api.the-odds-api.com" not in r.url for r in world.apis.calls)

    def test_network_failure_is_recorded_and_backs_off(self, world: World) -> None:
        world.apis.down = True
        report = world.collector().run_cycle()
        assert {line.status for line in report.lines} == {"failed_network"}
        assert all("rede em baixo" in line.detail for line in report.lines)
        assert not report.new_data

    def test_api_football_refusal_backs_off_with_a_note(self, tmp_path: Path) -> None:
        clock = ManualClock(NOW)
        apis = FakeApis(clock)
        apis.apif_body = json.dumps(
            {
                "get": "fixtures",
                "parameters": {"league": "39", "season": "2026"},
                "errors": {"plan": "época fora do plano (teste)"},
                "results": 0,
                "paging": {"current": 1, "total": 1},
                "response": [],
            }
        ).encode()
        data = settings_data(tmp_path, api_football={"enabled": True})
        with SqliteStore(tmp_path / "evquant.sqlite") as store:
            world = World(clock, apis, store, load_orchestrator_settings(data), [])
            collector = world.collector(Secrets(None, APIF_KEY))
            first = collector.run_cycle()
            assert ("jogos liga 39 época 2026", "failed_http") in statuses(first)
            assert any("API-Football recusou a liga 39 época 2026" in n for n in first.notes)
            assert all(APIF_KEY not in r.request_key() for r in apis.calls)
            clock.advance(timedelta(hours=13))  # TTL de jogos (12 h) vencido, recuo (24 h) não
            second = collector.run_cycle()
            assert all(not s[0].startswith("jogos") for s in statuses(second))
            clock.advance(timedelta(hours=12))
            third = collector.run_cycle()
            assert ("jogos liga 39 época 2026", "failed_http") in statuses(third)


class TestLiveFeed:
    def test_feed_from_cache_is_v3_with_provisional_teams(self, world: World) -> None:
        world.collector().run_cycle()
        t = world.clock.now_utc()
        sources = build_sources(world.settings, SECRETS)
        live = build_live_feed(
            world.store,
            world.settings,
            sources,
            load_alias_config(ALIASES.read_text("utf-8")),
            t,
        )
        feed = live.build.feed
        assert feed.schema_version == "mesa-feed/3"
        assert feed.generated_at_utc == t
        assert len(feed.matches) == 2
        assert all(m.kickoff_utc > t for m in feed.matches)
        assert {len(m.markets) for m in feed.matches} == {1}
        market = feed.matches[0].markets[0]
        assert market.sharp.book == "pinnacle"
        assert [q.book for q in market.targets] == ["betclic_fr"]
        assert set(live.aliases.provisional.values()) == {
            "toa.arsenal",
            "toa.chelsea",
            "toa.liverpool",
            "toa.brighton_and_hove_albion",
        }
        # o CSV traz o jogo futuro de amanhã: fica de fora (só odds da The Odds API contam)
        assert {f.source for f in live.inputs.batch.fixtures if f.kickoff_utc > t} == {THE_ODDS_API}
        write_feed(live.build, world.settings.feed.json_path, world.settings.feed.csv_path)
        again = read_feed_json(world.settings.feed.json_path.read_bytes())
        assert again == feed
        assert world.settings.feed.csv_path is not None
        assert world.settings.feed.csv_path.read_text("utf-8").startswith("schema_version")

    def test_reviewed_aliases_connect_odds_to_history(self, world: World) -> None:
        world.collector().run_cycle()
        t = world.clock.now_utc()
        sources = build_sources(world.settings, SECRETS)
        config = load_alias_config(ALIASES.read_text("utf-8"))
        inputs = gather_inputs(world.store, world.settings, sources, t)
        missing = missing_team_aliases(config, inputs.odds_fixtures)
        suggestions = {m.alias: m.suggestion for m in missing}
        assert suggestions["Arsenal"] == "eng.arsenal"
        assert suggestions["Brighton and Hove Albion"] is None
        reviewed = apply_suggestions(config, missing)
        live = build_live_feed(world.store, world.settings, sources, reviewed, t)
        assert live.aliases.provisional == {
            "Brighton and Hove Albion": "toa.brighton_and_hove_albion"
        }
        ids = sorted(m.match_id for m in live.build.feed.matches)
        assert "eng.arsenal" in ids[0]
        assert "eng.chelsea" in ids[0]
        assert "eng.liverpool" in ids[1]
        assert "toa.brighton_and_hove_albion" in ids[1]
        table = AliasTable.from_config(reviewed)
        assert table.resolve(EntityKind.TEAM, THE_ODDS_API, "Chelsea") == "eng.chelsea"

    def test_rescheduled_kickoff_uses_the_latest_observation(self, world: World) -> None:
        collector = world.collector()
        collector.run_cycle()
        world.apis.kickoffs["e-ars-che"] = ARS_CHE + timedelta(hours=2)  # remarcado no mesmo dia
        world.clock.set(NOW + timedelta(hours=3, minutes=5))
        collector.run_cycle()
        t = world.clock.now_utc()
        sources = build_sources(world.settings, SECRETS)
        live = build_live_feed(
            world.store, world.settings, sources, load_alias_config(ALIASES.read_text("utf-8")), t
        )
        kickoffs = sorted(m.kickoff_utc for m in live.build.feed.matches)
        assert kickoffs == [ARS_CHE + timedelta(hours=2), LIV_BHA]

    def test_decision_time_hides_later_fetches(self, world: World) -> None:
        world.collector().run_cycle()
        sources = build_sources(world.settings, SECRETS)
        before = gather_inputs(world.store, world.settings, sources, NOW - timedelta(seconds=1))
        assert before.batch.odds == ()
        assert before.batch.fixtures == ()


class TestLockAndCli:
    def test_lock_is_exclusive_and_released(self, tmp_path: Path) -> None:
        path = tmp_path / "x.lock"
        with RunLock(path):
            assert path.read_text().strip().isdigit()
            with pytest.raises(LockBusyError):
                RunLock(path).__enter__()
        with RunLock(path):
            pass_through = True
        assert pass_through

    def _runtime(self, clock: ManualClock, apis: FakeApis) -> tuple[Runtime, io.StringIO]:
        out = io.StringIO()

        def sleep(seconds: float) -> None:
            clock.advance(timedelta(seconds=seconds))

        return (
            Runtime(
                clock=clock,
                transport=apis,
                sleep=sleep,
                environ={},
                out=out,
                err=out,
            ),
            out,
        )

    def test_cli_run_status_feed_and_aliases(self, tmp_path: Path) -> None:
        clock = ManualClock(NOW)
        apis = FakeApis(clock)
        config = tmp_path / "orchestrator.yaml"
        data = settings_data(tmp_path)
        config.write_text(yaml.safe_dump(data), encoding="utf-8")
        env = tmp_path / ".env"
        # Bloco de Notas do Windows pode gravar com BOM: tem de ser aceite
        env.write_text(f"# chaves\nTHE_ODDS_API_KEY={TOA_KEY}\n", encoding="utf-8-sig")
        common = ["--config", str(config), "--env-file", str(env)]
        runtime, out = self._runtime(clock, apis)

        assert main(["run", *common], runtime) == 0
        text = out.getvalue()
        assert "[stored] the_odds_api: odds soccer_epl" in text
        assert "feed: a regenerar (dados novos)" in text
        assert "feed mesa-feed/3" in text
        assert "2 jogos" in text
        assert TOA_KEY not in text
        feed_path = tmp_path / "feed.json"
        assert read_feed_json(feed_path.read_bytes()).generated_at_utc == clock.now_utc()

        clock.advance(timedelta(minutes=10))
        runtime, out = self._runtime(clock, apis)
        assert main(["run", "--loop", "--max-cycles", "3", *common], runtime) == 0
        text = out.getvalue()
        # ciclos às 10:10, 10:25 e 10:40: só o último encontra o feed das 10:00 com > 30 min
        assert text.count("ciclo ") == 3
        assert text.count("ainda atual") == 2
        assert "feed: a regenerar (feed de 2026-12-12 10:00 UTC (refresh_every))" in text

        runtime, out = self._runtime(clock, apis)
        assert main(["status", *common], runtime) == 0
        text = out.getvalue()
        assert "THE_ODDS_API_KEY=definida" in text
        assert "quota the_odds_api: usado 1/500" in text
        assert "salta soccer_epl: snapshot recente" in text
        status_file = tmp_path / "mesa-status.json"
        raw_status = status_file.read_text("utf-8")
        assert TOA_KEY not in raw_status
        status = read_status_json(raw_status)
        assert status.generated_at_utc == clock.now_utc()
        assert status.last_cycle_utc is not None  # do run anterior (o status não faz pedidos)
        assert {k.name: k.configured for k in status.keys} == {
            "THE_ODDS_API_KEY": True,
            "API_FOOTBALL_KEY": False,
        }
        toa = next(q for q in status.quotas if q.source == "the_odds_api")
        assert (toa.used, toa.limit, toa.period) == (1, 500, "month")
        assert status.feed_matches == 2
        assert status.feed_synthetic is False
        assert "Brighton and Hove Albion" in status.provisional_teams

        runtime, out = self._runtime(clock, apis)
        at = "2026-12-12T10:05:00Z"
        assert main(["feed", *common, "--generated-at", at], runtime) == 0
        assert read_feed_json(feed_path.read_bytes()).generated_at_utc == datetime(
            2026, 12, 12, 10, 5, tzinfo=UTC
        )

        runtime, out = self._runtime(clock, apis)
        reviewed = tmp_path / "aliases.yaml"
        assert main(["aliases-missing", *common, "--write", str(reviewed)], runtime) == 0
        text = out.getvalue()
        assert "'Arsenal': sugestão eng.arsenal" in text
        assert "'Brighton and Hove Albion': sem sugestão" in text
        merged = load_alias_config(reviewed.read_text("utf-8"))
        assert merged.version.endswith("+sugestoes")

        runtime, out = self._runtime(clock, apis)
        bad = ["aliases-missing", *common, "--write", str(ALIASES)]
        assert main(bad, runtime) == 2
        assert "tabela em uso" in out.getvalue()

    def test_cli_status_creates_the_data_folder(self, tmp_path: Path) -> None:
        clock = ManualClock(NOW)
        data = settings_data(tmp_path)
        data["database"] = str(tmp_path / "data" / "evquant.sqlite")  # pasta ainda não existe
        config = tmp_path / "orchestrator.yaml"
        config.write_text(yaml.safe_dump(data), encoding="utf-8")
        env = tmp_path / ".env"
        env.write_text(f"THE_ODDS_API_KEY=\nAPI_FOOTBALL_KEY={APIF_KEY}\n", encoding="utf-8")
        runtime, out = self._runtime(clock, FakeApis(clock))
        assert main(["status", "--config", str(config), "--env-file", str(env)], runtime) == 0
        text = out.getvalue()
        assert "THE_ODDS_API_KEY=ausente, API_FOOTBALL_KEY=definida" in text
        assert "vai na linha THE_ODDS_API_KEY=" in text
        assert (tmp_path / "data" / "evquant.sqlite").exists()

    def test_cli_set_key_writes_env_without_echo(self, tmp_path: Path) -> None:
        clock = ManualClock(NOW)
        env = tmp_path / ".env"
        env.write_text(
            "# chaves\nAPI_FOOTBALL_KEY=abc\nTHE_ODDS_API_KEY=velha\n", encoding="utf-8-sig"
        )
        runtime, out = self._runtime(clock, FakeApis(clock))
        prompts: list[str] = []

        def read_secret(prompt: str) -> str:
            prompts.append(prompt)
            return f"  {TOA_KEY}\n"

        runtime = replace(runtime, read_secret=read_secret)
        assert main(["set-key", "THE_ODDS_API_KEY", "--env-file", str(env)], runtime) == 0
        assert env.read_text("utf-8") == (
            f"# chaves\nAPI_FOOTBALL_KEY=abc\nTHE_ODDS_API_KEY={TOA_KEY}\n"
        )
        assert TOA_KEY not in out.getvalue()
        assert "não aparece" in prompts[0]
        runtime = replace(runtime, read_secret=lambda _: "tem espaços dentro")
        assert main(["set-key", "API_FOOTBALL_KEY", "--env-file", str(env)], runtime) == 2
        assert "nada gravado" in out.getvalue()
        assert "API_FOOTBALL_KEY=abc" in env.read_text("utf-8")

    def test_set_env_value(self) -> None:
        assert set_env_value("", "X", "1") == "X=1\n"
        assert set_env_value("export X = 0\nY=2\nX=3", "X", "1") == "X=1\nY=2\n"

    def test_cli_refuses_a_second_runner(self, tmp_path: Path) -> None:
        clock = ManualClock(NOW)
        config = tmp_path / "orchestrator.yaml"
        config.write_text(yaml.safe_dump(settings_data(tmp_path)), encoding="utf-8")
        runtime, out = self._runtime(clock, FakeApis(clock))
        with RunLock(tmp_path / "evquant.sqlite.lock"):
            code = main(
                ["run", "--config", str(config), "--env-file", str(tmp_path / "nada")], runtime
            )
        assert code == 2
        assert "erro:" in out.getvalue()

    def test_feed_due_rules(self, world: World, tmp_path: Path) -> None:
        due, why = feed_due(world.settings, None, NOW)
        assert due
        assert "ausente" in why
        world.settings.feed.json_path.write_text("{}", encoding="utf-8")
        assert feed_due(world.settings, None, NOW)[0]
