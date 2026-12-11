"""mesa-feed/1: JSON canónico, CSV com relatório de rejeições e gerador histórico causal."""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from evquant.core_contracts.errors import CausalityViolationError, FeedFormatError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import FeedMarket, MarketKind, MesaFeed, ProbabilitySource
from evquant.ingestion_cache.adapters.football_data_csv import FootballDataCsvAdapter
from evquant.ingestion_cache.ports import HistoryBatch
from evquant.normalization_alignment.canonical_ids import AliasTable
from evquant.presentation_alerts.feed import (
    FEED_CSV_COLUMNS,
    GeneratorConfig,
    feed_to_csv,
    feed_to_json,
    generate_feed_from_history,
    main,
    read_feed_csv,
    read_feed_json,
)

ROOT = Path(__file__).resolve().parents[2]
ALIASES = AliasTable.from_yaml((ROOT / "config" / "aliases.example.yaml").read_text("utf-8"))
FETCHED = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
GENERATED = datetime(2026, 1, 7, 19, 0, tzinfo=UTC)
HEADER = (
    "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,PSH,PSD,PSA,P>2.5,P<2.5,AHh,PAHH,PAHA,"
    "PSCH,PSCD,PSCA,B365H,B365D,B365A,B365>2.5,B365<2.5,B365AHH,B365AHA"
)
# Linhas reais de mmz4281/2526/E0.csv (colunas acima).
ROWS = (
    "E0,07/01/2026,19:30,Bournemouth,Tottenham,3,2,2.14,3.72,3.36,1.75,2.17,-0.25,1.87,2.04,"
    "2.25,3.64,3.23,2.1,3.6,3.3,1.73,2.1,1.85,2",
    "E0,07/01/2026,19:30,Brentford,Sunderland,3,0,1.85,3.63,4.56,2.08,1.83,-0.5,1.85,2.06,"
    "2.08,3.17,4.3,1.85,3.5,4.33,2.05,1.8,1.85,2",
    "E0,07/01/2026,19:30,Crystal Palace,Aston Villa,0,0,3.14,3.4,2.38,1.94,1.94,0.25,1.86,"
    "2.05,3.08,3.4,2.45,3.1,3.3,2.3,1.93,1.93,1.85,2",
    "E0,07/01/2026,20:15,Burnley,Man United,2,2,4.92,4.15,1.69,1.75,2.16,0.75,2.02,1.89,"
    "4.98,3.87,1.74,4.75,4,1.7,1.73,2.1,1.98,1.88",
    "E0,04/01/2026,12:30,Leeds,Man United,1,1,2.71,3.57,2.61,1.85,2.05,0,1.99,1.92,2.77,"
    "3.4,2.68,2.7,3.3,2.63,1.83,2.03,1.98,1.88",
)


def history() -> HistoryBatch:
    body = ("\r\n".join([HEADER, *ROWS]) + "\r\n").encode("utf-8")
    adapter = FootballDataCsvAdapter(books=("pinnacle", "bet365"))
    return adapter.parse_history(body, fetched_at_utc=FETCHED)


def build_feed(at: datetime = GENERATED) -> MesaFeed:
    return generate_feed_from_history(history(), ALIASES, generated_at_utc=at).feed


class TestGenerator:
    def test_only_upcoming_with_available_odds(self) -> None:
        build = generate_feed_from_history(history(), ALIASES, generated_at_utc=GENERATED)
        feed = build.feed
        assert [m.home for m in feed.matches] == ["Bournemouth", "Brentford", "Crystal Palace"]
        assert build.not_upcoming == 1  # Leeds–Man United já jogou
        # Burnley 20:15: odds com proxy 19:15 > 19:00 ainda não existiam → fora do feed
        assert any("burnley" in r.locator and "missing" in r.reason for r in build.skipped)
        for match in feed.matches:
            assert match.kickoff_utc > feed.generated_at_utc
            assert [m.market for m in match.markets] == [
                MarketKind.ONE_X_TWO,
                MarketKind.ASIAN_HANDICAP,
                MarketKind.OVER_UNDER,
            ]
            for market in match.markets:
                for quote in market.quotes():
                    assert quote.effective_ts_utc <= feed.generated_at_utc
                    assert QualityFlag.BACKFILL_PROXY_TS in quote.flags
                assert market.p_source is ProbabilitySource.MARKET_FAIR
                assert market.p_used == market.p_market_fair
                assert QualityFlag.MODEL_MISSING in market.flags

    def test_closing_odds_never_used(self) -> None:
        x12 = build_feed().matches[0].markets[0]
        assert x12.sharp.odds == (2.14, 3.72, 3.36)  # PSH/PSD/PSA, nunca PSCH/PSCD/PSCA
        assert x12.targets[0].odds == (2.1, 3.6, 3.3)
        assert x12.devig_method == "shin"
        ah = build_feed().matches[0].markets[1]
        assert (ah.line, ah.devig_method) == (-0.25, "power")

    def test_before_odds_exist_feed_is_empty(self) -> None:
        build = generate_feed_from_history(
            history(), ALIASES, generated_at_utc=GENERATED - timedelta(hours=1)
        )
        assert build.feed.matches == ()
        assert build.skipped

    def test_deterministic_and_config_hashed(self) -> None:
        assert feed_to_json(build_feed()) == feed_to_json(build_feed())
        other = generate_feed_from_history(
            history(),
            ALIASES,
            generated_at_utc=GENERATED,
            config=GeneratorConfig(target_books=()),
        ).feed
        assert other.config_hash != build_feed().config_hash
        assert all(m.targets == () for match in other.matches for m in match.markets)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"sharp_book": "bet365", "target_books": ("bet365",)},
            {"target_books": ("bet365", "bet365")},
            {"max_staleness": timedelta(0)},
        ],
    )
    def test_bad_config(self, kwargs: dict[str, object]) -> None:
        with pytest.raises(ValueError, match=r"sharp|repetidas|max_staleness"):
            GeneratorConfig(**kwargs)  # type: ignore[arg-type]

    def test_cli_writes_json_and_csv(self, tmp_path: Path) -> None:
        src = tmp_path / "E0.csv"
        src.write_text("\n".join([HEADER, *ROWS]) + "\n", encoding="utf-8")
        out_json, out_csv = tmp_path / "f.json", tmp_path / "f.csv"
        code = main(
            [
                "--csv",
                str(src),
                "--aliases",
                str(ROOT / "config" / "aliases.example.yaml"),
                "--generated-at",
                "2026-01-07T19:00:00Z",
                "--json",
                str(out_json),
                "--out-csv",
                str(out_csv),
            ]
        )
        assert code == 0
        from_json = read_feed_json(out_json.read_text("utf-8"))
        assert read_feed_csv(out_csv.read_text("utf-8")).feed == from_json
        assert len(from_json.matches) == 3


class TestJson:
    def test_roundtrip_and_bytes(self) -> None:
        feed = build_feed()
        text = feed_to_json(feed)
        assert read_feed_json(text) == feed
        assert read_feed_json(text.encode("utf-8")) == feed
        assert '"generated_at_utc":"2026-01-07T19:00:00.000000Z"' in text

    def test_invalid_is_format_error(self) -> None:
        with pytest.raises(FeedFormatError):
            read_feed_json("{}")
        with pytest.raises(FeedFormatError):
            read_feed_json("não é json")

    def test_look_ahead_is_causality_not_format(self) -> None:
        text = feed_to_json(build_feed()).replace(
            '"effective_ts_utc":"2026-01-07T18:30:00.000000Z"',
            '"effective_ts_utc":"2026-01-07T19:00:00.000001Z"',
            1,
        )
        with pytest.raises(CausalityViolationError):
            read_feed_json(text)


def test_feed_market_line_negative_zero_is_normalized() -> None:
    markets = build_feed().matches[0].markets
    market = next(m for m in markets if m.market is MarketKind.ASIAN_HANDICAP)
    data = market.model_dump(mode="json")
    data["line"] = -0.0
    line = FeedMarket.model_validate(data).line
    assert line == 0.0
    assert math.copysign(1.0, line or 0.0) == 1.0


def csv_lines() -> list[str]:
    return feed_to_csv(build_feed()).splitlines()


def edit(lines: list[str], index: int, column: str, value: str) -> list[str]:
    head = lines[0].split(",")
    col = head.index(column)
    cells = lines[index].split(",")
    cells[col] = value
    return [*lines[:index], ",".join(cells), *lines[index + 1 :]]


class TestCsv:
    def test_roundtrip(self) -> None:
        feed = build_feed()
        report = read_feed_csv(feed_to_csv(feed))
        assert report.feed == feed
        assert report.rejected == ()
        assert report.rows_read == 18  # 3 jogos × 3 mercados × (sharp + bet365)
        assert tuple(feed_to_csv(feed).splitlines()[0].split(",")) == FEED_CSV_COLUMNS

    def test_bom_and_crlf(self) -> None:
        text = "﻿" + "\r\n".join(csv_lines()) + "\r\n"
        assert read_feed_csv(text).feed == build_feed()

    def test_bad_target_row_drops_only_that_quote(self) -> None:
        lines = edit(csv_lines(), 2, "odds", "1.0|3.6|3.3")  # linha 3 do ficheiro = bet365 1X2
        report = read_feed_csv("\n".join(lines))
        assert [r.locator for r in report.rejected] == ["linha 3"]
        first = report.feed.matches[0].markets[0]
        assert first.targets == ()
        assert len(report.feed.matches) == 3

    def test_bad_sharp_row_rejects_market(self) -> None:
        lines = edit(csv_lines(), 1, "odds", "abc")
        report = read_feed_csv("\n".join(lines))
        assert [r.locator for r in report.rejected] == ["linha 2", "linha 3"]
        assert "sharp" in report.rejected[1].reason
        assert len(report.feed.matches[0].markets) == 2

    def test_inconsistent_market_fields(self) -> None:
        lines = edit(csv_lines(), 2, "p_used", "0.5|0.3|0.2")
        report = read_feed_csv("\n".join(lines))
        assert report.rejected[0].locator == "linhas 2, 3"
        assert "diferentes" in report.rejected[0].reason

    def test_probabilities_must_sum_to_one(self) -> None:
        lines = edit(csv_lines(), 1, "p_used", "0.5|0.3|0.3")
        lines = edit(lines, 2, "p_used", "0.5|0.3|0.3")
        report = read_feed_csv("\n".join(lines))
        assert report.rejected[0].locator == "linhas 2, 3"

    def test_bad_role_and_flags(self) -> None:
        lines = edit(csv_lines(), 2, "role", "outra")
        lines = edit(lines, 4, "quote_flags", "inventada")
        report = read_feed_csv("\n".join(lines))
        assert [r.locator for r in report.rejected] == ["linha 3", "linha 5"]

    def test_inconsistent_match_fields(self) -> None:
        lines = edit(csv_lines(), 3, "home", "Outra")
        lines = edit(lines, 4, "home", "Outra")
        report = read_feed_csv("\n".join(lines))
        assert report.rejected[0].locator == "linhas 2, 3, 4, 5, 6, 7"
        assert len(report.feed.matches) == 2

    @pytest.mark.parametrize(
        ("column", "value", "message"),
        [
            ("schema_version", "mesa-feed/2", "schema_version"),
            ("generated_at_utc", "2026-01-07 19:00", "formato"),
            ("generated_at_utc", "", "vazio"),
        ],
    )
    def test_file_level_errors(self, column: str, value: str, message: str) -> None:
        lines = csv_lines()
        for i in range(1, len(lines)):
            lines = edit(lines, i, column, value)
        with pytest.raises(FeedFormatError, match=message):
            read_feed_csv("\n".join(lines))

    def test_mixed_feed_fields_and_missing_columns(self) -> None:
        with pytest.raises(FeedFormatError, match="diferentes"):
            read_feed_csv("\n".join(edit(csv_lines(), 3, "model_version", "outro/1")))
        with pytest.raises(FeedFormatError, match="sem colunas"):
            read_feed_csv("a,b\n1,2\n")
        with pytest.raises(FeedFormatError, match="sem linhas"):
            read_feed_csv(csv_lines()[0] + "\n")

    @pytest.mark.parametrize("odds", ["inf|3.6|3.3", "2.5 |3.6|3.3", "1_000|3.6|3.3", "0x2|3|3"])
    def test_numbers_are_plain_decimals(self, odds: str) -> None:
        # float() aceitaria "inf", espaços e "1_000"; o contrato (e o quant.js) não.
        report = read_feed_csv("\n".join(edit(csv_lines(), 2, "odds", odds)))
        assert [r.locator for r in report.rejected] == ["linha 3"]

    def test_non_numeric_line_rejects_market(self) -> None:
        lines = edit(csv_lines(), 3, "line", "-1/4")
        lines = edit(lines, 4, "line", "-1/4")
        report = read_feed_csv("\n".join(lines))
        assert report.rejected[0].locator == "linhas 4, 5"

    def test_empty_odds_reject_the_market_not_the_row(self) -> None:
        report = read_feed_csv("\n".join(edit(csv_lines(), 2, "odds", "")))
        assert [r.locator for r in report.rejected] == ["linhas 2, 3"]

    @pytest.mark.parametrize(
        ("column", "value"), [("config_hash", "sha256:xyz"), ("model_version", " ")]
    )
    def test_bad_feed_header_is_format_error(self, column: str, value: str) -> None:
        lines = csv_lines()
        for i in range(1, len(lines)):
            lines = edit(lines, i, column, value)
        with pytest.raises(FeedFormatError, match=column):
            read_feed_csv("\n".join(lines))

    def test_strict_timestamp_shape(self) -> None:
        # Mesma largura que o formato persistido, mas com dia " 7": o strptime aceitaria.
        report = read_feed_csv(
            "\n".join(edit(csv_lines(), 2, "fetched_at_utc", "2026-01- 7T18:30:00.000000Z"))
        )
        assert [r.locator for r in report.rejected] == ["linha 3"]

    def test_csv_module_error_is_format_error(self) -> None:
        lines = edit(csv_lines(), 2, "book", "x" * 200_000)
        with pytest.raises(FeedFormatError, match="CSV ilegível"):
            read_feed_csv("\n".join(lines))

    def test_look_ahead_propagates(self) -> None:
        lines = csv_lines()
        for i in range(1, len(lines)):
            lines = edit(lines, i, "generated_at_utc", "2026-01-07T18:00:00.000000Z")
        with pytest.raises(CausalityViolationError):
            read_feed_csv("\n".join(lines))


class TestCommittedExamples:
    def test_json_and_csv_examples_agree(self) -> None:
        folder = ROOT / "app" / "examples"
        feed = read_feed_json((folder / "mesa-feed-exemplo.json").read_text("utf-8"))
        report = read_feed_csv((folder / "mesa-feed-exemplo.csv").read_text("utf-8"))
        assert report.rejected == ()
        assert report.feed == feed
        assert len(feed.matches) == 6
        assert feed.model_version == "market-fair/1"
