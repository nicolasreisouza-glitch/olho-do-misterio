"""mesa-feed/1 e /2: JSON canónico, CSV com relatório de rejeições e gerador histórico causal."""

from __future__ import annotations

import itertools
import json
import math
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from evquant.core_contracts.errors import CausalityViolationError, FeedFormatError
from evquant.core_contracts.numeric import logarithmic_pool
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import (
    FeedMarket,
    MarketKey,
    MarketKind,
    MesaFeed,
    ProbabilitySource,
    is_quarter_line,
)
from evquant.ingestion_cache.adapters.football_data_csv import FootballDataCsvAdapter
from evquant.ingestion_cache.ports import HistoryBatch
from evquant.modeling_calibration.dixon_coles import market_probabilities, score_matrix
from evquant.modeling_calibration.market_blend import BlendConfig
from evquant.normalization_alignment.canonical_ids import AliasTable
from evquant.presentation_alerts.feed import (
    BLENDED_MODEL,
    FEED_CSV_COLUMNS,
    FEED_CSV_COLUMNS_V2,
    FeedBuild,
    GeneratorConfig,
    ModelSettings,
    feed_to_csv,
    feed_to_json,
    generate_feed_from_history,
    main,
    model_inconsistency,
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
    data["flags"] = [f for f in data["flags"] if f != QualityFlag.KELLY_BINARY_APPROX.value]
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
            ("schema_version", "mesa-feed/3", "schema_version"),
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
    @pytest.mark.parametrize(
        ("stem", "version", "model_version"),
        [
            ("mesa-feed-exemplo", "mesa-feed/2", BLENDED_MODEL),
            ("mesa-feed-v1-exemplo", "mesa-feed/1", "market-fair/1"),
        ],
    )
    def test_json_and_csv_examples_agree(self, stem: str, version: str, model_version: str) -> None:
        folder = ROOT / "app" / "examples"
        feed = read_feed_json((folder / f"{stem}.json").read_text("utf-8"))
        report = read_feed_csv((folder / f"{stem}.csv").read_text("utf-8"))
        assert report.rejected == ()
        assert report.feed == feed
        assert len(feed.matches) == 6
        assert (feed.schema_version, feed.model_version) == (version, model_version)
        assert feed_to_json(feed) + "\n" == (folder / f"{stem}.json").read_text("utf-8")


# --------------------------------------------------------------------------- mesa-feed/2

SYNTH_TEAMS = (
    "Arsenal",
    "Aston Villa",
    "Bournemouth",
    "Brentford",
    "Burnley",
    "Chelsea",
    "Crystal Palace",
    "Leeds",
    "Liverpool",
    "Man United",
    "Sunderland",
    "Tottenham",
)


def _price(p: float, margin: float) -> str:
    return f"{1.0 / (p * margin):.2f}"


def synthetic_rows(seed: int = 7, start: date = date(2025, 8, 16)) -> list[str]:
    """Época sintética (ida e volta, 12 equipas) com golos Poisson e odds justas do modelo."""
    rng = np.random.default_rng(seed)
    attack = dict(zip(SYNTH_TEAMS, rng.normal(0.0, 0.25, len(SYNTH_TEAMS)), strict=True))
    defence = dict(zip(SYNTH_TEAMS, rng.normal(0.0, 0.25, len(SYNTH_TEAMS)), strict=True))
    pairs = [(h, a) for h in SYNTH_TEAMS for a in SYNTH_TEAMS if h != a]
    order = rng.permutation(len(pairs))
    rows: list[str] = []
    for slot, index in enumerate(order):
        home, away = pairs[int(index)]
        day = start + timedelta(days=3 * (slot // 4))
        lam = math.exp(0.15 + 0.25 + attack[home] - defence[away])
        mu = math.exp(0.15 + attack[away] - defence[home])
        matrix = score_matrix(lam, mu, 0.0)
        x12 = market_probabilities(matrix, MarketKey(kind=MarketKind.ONE_X_TWO)).probabilities
        over = market_probabilities(
            matrix, MarketKey(kind=MarketKind.OVER_UNDER, line=2.5)
        ).probabilities
        ah = market_probabilities(
            matrix, MarketKey(kind=MarketKind.ASIAN_HANDICAP, line=0.0)
        ).probabilities
        hg, ag = int(rng.poisson(lam)), int(rng.poisson(mu))
        ps = [_price(p, 1.03) for p in x12]
        b365 = [_price(p, 1.06) for p in x12]
        rows.append(
            ",".join(
                [
                    "E0",
                    day.strftime("%d/%m/%Y"),
                    "15:00",
                    home,
                    away,
                    str(hg),
                    str(ag),
                    *ps,
                    _price(over[0], 1.03),
                    _price(over[1], 1.03),
                    "0",
                    _price(ah[0], 1.03),
                    _price(ah[1], 1.03),
                    *ps,
                    *b365,
                    _price(over[0], 1.06),
                    _price(over[1], 1.06),
                    _price(ah[0], 1.06),
                    _price(ah[1], 1.06),
                ]
            )
        )
    return rows


def model_history(extra: tuple[str, ...] = ()) -> HistoryBatch:
    body = ("\r\n".join([HEADER, *synthetic_rows(), *ROWS, *extra]) + "\r\n").encode("utf-8")
    adapter = FootballDataCsvAdapter(books=("pinnacle", "bet365"))
    return adapter.parse_history(body, fetched_at_utc=FETCHED)


def model_config(**blend: Any) -> GeneratorConfig:
    return GeneratorConfig(model=ModelSettings(blend=BlendConfig(**blend)))


@pytest.fixture(scope="module")
def model_build() -> FeedBuild:
    return generate_feed_from_history(
        model_history(), ALIASES, generated_at_utc=GENERATED, config=model_config()
    )


class TestModelFeed:
    def test_v2_structure_and_invariants(self, model_build: FeedBuild) -> None:
        feed = model_build.feed
        assert (feed.schema_version, feed.model_version) == ("mesa-feed/2", BLENDED_MODEL)
        assert [m.home for m in feed.matches] == ["Bournemouth", "Brentford", "Crystal Palace"]
        (report,) = model_build.models
        assert report.fit is not None
        assert report.fit.status.value == "fitted"
        assert report.oos.n >= BlendConfig().oos_min_matches
        for match in feed.matches:
            assert match.model is not None
            assert match.model.fit_t_decision_utc <= feed.generated_at_utc
            assert QualityFlag.XG_MISSING in match.model.flags
            assert model_inconsistency(match) is None
            for market in match.markets:
                blend = market.blend
                assert blend is not None
                assert market.p_source is ProbabilitySource.MODEL
                assert market.p_used == market.p_model
                assert QualityFlag.MODEL_MISSING not in market.flags
                assert 0.0 < blend.weight <= BlendConfig().max_model_weight
                assert market.p_model is not None
                pooled = logarithmic_pool(blend.p_model_raw, market.p_market_fair, blend.weight)
                assert max(abs(a - b) for a, b in zip(market.p_model, pooled, strict=True)) < 1e-12
                quarter = is_quarter_line(market.line)
                assert (QualityFlag.KELLY_BINARY_APPROX in market.flags) is quarter

    def test_json_and_csv_roundtrip(self, model_build: FeedBuild) -> None:
        feed = model_build.feed
        assert read_feed_json(feed_to_json(feed)) == feed
        report = read_feed_csv(feed_to_csv(feed))
        assert report.rejected == ()
        assert report.feed == feed
        assert feed_to_csv(feed).splitlines()[0].split(",") == list(FEED_CSV_COLUMNS_V2)

    def test_deterministic(self, model_build: FeedBuild) -> None:
        again = generate_feed_from_history(
            model_history(), ALIASES, generated_at_utc=GENERATED, config=model_config()
        )
        assert feed_to_json(again.feed) == feed_to_json(model_build.feed)
        assert again.feed.config_hash != build_feed().config_hash
        other = generate_feed_from_history(
            model_history(),
            ALIASES,
            generated_at_utc=GENERATED,
            config=model_config(max_model_weight=0.4),
        )
        assert other.feed.config_hash != model_build.feed.config_hash

    def test_tampered_model_is_rejected(self, model_build: FeedBuild) -> None:
        data = json.loads(feed_to_json(model_build.feed))
        data["matches"][0]["model"]["lambda_home"] *= 1.01
        with pytest.raises(FeedFormatError, match="não reproduz"):
            read_feed_json(json.dumps(data))
        lines = feed_to_csv(model_build.feed).splitlines()
        id_col = FEED_CSV_COLUMNS_V2.index("match_id")
        lam_col = FEED_CSV_COLUMNS_V2.index("lambda_home")
        first = lines[1].split(",")[id_col]
        for i in range(1, len(lines)):
            cells = lines[i].split(",")
            if cells[id_col] == first and cells[lam_col]:
                lines = edit(lines, i, "lambda_home", repr(float(cells[lam_col]) * 1.01))
        report = read_feed_csv("\n".join(lines))
        assert first not in {m.match_id for m in report.feed.matches}
        assert any("não reproduz" in r.reason for r in report.rejected)

    def test_future_results_cannot_leak(self, model_build: FeedBuild) -> None:
        # Jogos futuros com resultados e odds absurdos: nada disto existe em GENERATED.
        future = tuple(
            f"E0,{d:02d}/02/2026,15:00,{h},{a},9,0,1.01,30,50,1.01,30,0,1.01,30,"
            "1.01,30,50,1.01,30,50,1.01,30,1.01,30"
            for d, (h, a) in enumerate(itertools.permutations(SYNTH_TEAMS[:4], 2), start=1)
        )
        leaked = generate_feed_from_history(
            model_history(future), ALIASES, generated_at_utc=GENERATED, config=model_config()
        )
        assert feed_to_json(leaked.feed) == feed_to_json(model_build.feed)
        (report,) = leaked.models
        assert report.oos.n == model_build.models[0].oos.n

    def test_short_oos_track_record_is_flagged(self, model_build: FeedBuild) -> None:
        build = generate_feed_from_history(
            model_history(),
            ALIASES,
            generated_at_utc=GENERATED,
            config=model_config(oos_min_matches=100_000),
        )
        for match, base in zip(build.feed.matches, model_build.feed.matches, strict=True):
            for market, ref in zip(match.markets, base.markets, strict=True):
                assert QualityFlag.OOS_INSUFFICIENT in market.flags
                assert QualityFlag.OOS_INSUFFICIENT not in ref.flags
                assert market.blend is not None
                assert ref.blend is not None
                assert market.blend.weight == ref.blend.weight

    def test_no_oos_track_record_is_market_only(self) -> None:
        build = generate_feed_from_history(
            model_history(),
            ALIASES,
            generated_at_utc=GENERATED,
            config=GeneratorConfig(model=ModelSettings(oos_window=timedelta(seconds=1))),
        )
        assert build.models[0].oos.n == 0
        for match in build.feed.matches:
            for market in match.markets:
                assert market.blend is not None
                assert market.blend.weight == 0.0
                assert market.p_model == market.p_market_fair
                assert QualityFlag.BLEND_MARKET_ONLY in market.flags
                assert QualityFlag.OOS_INSUFFICIENT in market.flags

    def test_insufficient_history_never_drives_the_blend(self) -> None:
        build = generate_feed_from_history(
            history(), ALIASES, generated_at_utc=GENERATED, config=model_config()
        )
        assert build.feed.schema_version == "mesa-feed/2"
        for match in build.feed.matches:
            assert match.model is not None
            assert QualityFlag.INSUFFICIENT_HISTORY in match.model.flags
            for market in match.markets:
                assert market.blend is not None
                assert market.blend.weight == 0.0
                assert QualityFlag.BLEND_MARKET_ONLY in market.flags

    def test_bad_model_settings(self) -> None:
        with pytest.raises(ValueError, match="oos_window"):
            ModelSettings(oos_window=timedelta(0))

    def test_cli_model_writes_v2(self, tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
        src = tmp_path / "E0.csv"
        src.write_text("\n".join([HEADER, *synthetic_rows(), *ROWS]) + "\n", encoding="utf-8")
        out_json, out_csv = tmp_path / "f.json", tmp_path / "f.csv"
        argv = [
            "--csv",
            str(src),
            "--aliases",
            str(ROOT / "config" / "aliases.example.yaml"),
            "--generated-at",
            "2026-01-07T19:00:00Z",
            "--model",
            "--json",
            str(out_json),
            "--out-csv",
            str(out_csv),
        ]
        assert main(argv) == 0
        feed = read_feed_json(out_json.read_text("utf-8"))
        assert feed.schema_version == "mesa-feed/2"
        assert read_feed_csv(out_csv.read_text("utf-8")).feed == feed
        assert "eng.premier_league" in capsys.readouterr().out


class TestCsvVersions:
    def test_v1_file_with_v2_fields_is_format_error(self, model_build: FeedBuild) -> None:
        lines = feed_to_csv(model_build.feed).splitlines()
        for i in range(1, len(lines)):
            lines = edit(lines, i, "schema_version", "mesa-feed/1")
        with pytest.raises(FeedFormatError, match="campos de mesa-feed/2"):
            read_feed_csv("\n".join(lines))

    def test_v2_file_needs_v2_columns(self) -> None:
        lines = csv_lines()
        lines = [
            lines[0],
            *(edit(lines, i, "schema_version", "mesa-feed/2")[i] for i in range(1, len(lines))),
        ]
        with pytest.raises(FeedFormatError, match="sem colunas"):
            read_feed_csv("\n".join(lines))
