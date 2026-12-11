"""Adaptador Football-Data: linhas reais de 2025/26 (subconjunto de colunas com os nomes exatos)."""

from __future__ import annotations

from datetime import UTC, date, datetime, time, timedelta

import pytest

from evquant.core_contracts.errors import ConfigurationError, SourcePayloadError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import MarketKind
from evquant.ingestion_cache.adapters.football_data_csv import (
    FootballDataCsvAdapter,
    london_to_utc,
    season_code,
)
from evquant.ingestion_cache.ports import HttpResponse, ResponseKind

FETCHED = datetime(2026, 12, 10, 9, 0, tzinfo=UTC)
HEADER = (
    "Div,Date,Time,HomeTeam,AwayTeam,FTHG,FTAG,PSH,PSD,PSA,P>2.5,P<2.5,AHh,PAHH,PAHA,"
    "PSCH,PSCD,PSCA,PC>2.5,PC<2.5,AHCh,PCAHH,PCAHA,B365H,B365D,B365A"
)
# Linhas copiadas de mmz4281/2526/E0.csv e SP1.csv (colunas acima).
LIVERPOOL = (
    "E0,15/08/2025,20:00,Liverpool,Bournemouth,4,2,1.28,6.56,9.07,1.37,3.26,-1.5,1.9,2.03,"
    "1.29,6.55,9.75,1.41,2.95,-1.75,2.07,1.85,1.3,6,8.5"
)
REAL_MADRID = (
    "SP1,19/08/2025,20:00,Real Madrid,Osasuna,1,0,1.23,6.99,12.34,1.52,2.6,-2,2.14,1.76,"
    "1.22,7.32,12.82,1.47,2.73,-2,2.07,1.85,1.22,6.25,13"
)
# Jogo futuro: sem resultado nem odds de fecho.
UPCOMING = (
    "E0,20/12/2025,15:00,Arsenal,Chelsea,,,2.1,3.5,3.6,1.8,2.05,-0.25,1.95,1.95,,,,,,,,,2.1,3.4,3.5"
)
PARTIAL = "E0,21/12/2025,15:00,Leeds,Wolves,,,2.1,,3.6,,,,,,,,,,,,,,,,"
BAD_DATE = "E0,32/13/2025,15:00,Leeds,Wolves,,,,,,,,,,,,,,,,,,,,,"
NO_TIME = "E0,22/12/2025,,Leeds,Wolves,,,,,,,,,,,,,,,,,,,,,"
EMPTY = ",,,,,,,,,,,,,,,,,,,,,,,,,"


def csv_body(*rows: str) -> bytes:
    return ("﻿" + "\r\n".join([HEADER, *rows]) + "\r\n").encode("utf-8")


def test_season_code_and_request() -> None:
    assert season_code(2025) == "2526"
    assert season_code(1999) == "9900"
    with pytest.raises(ConfigurationError):
        season_code(1992)
    request = FootballDataCsvAdapter().build_history_request("E0", 2025)
    assert request.url == "https://www.football-data.co.uk/mmz4281/2526/E0.csv"
    assert request.params == ()
    with pytest.raises(ConfigurationError, match="âmbito"):
        FootballDataCsvAdapter().build_history_request("E1", 2025)


def test_london_time_to_utc() -> None:
    # Verificação empírica documentada no adaptador: 21:00 CEST aparece como "20:00".
    assert london_to_utc(date(2025, 8, 19), time(20, 0)) == datetime(2025, 8, 19, 19, 0, tzinfo=UTC)
    assert london_to_utc(date(2025, 12, 20), time(15, 0)) == datetime(
        2025, 12, 20, 15, 0, tzinfo=UTC
    )
    with pytest.raises(ValueError, match="ambígua ou inexistente"):
        london_to_utc(date(2025, 10, 26), time(1, 30))  # hora repetida
    with pytest.raises(ValueError, match="ambígua ou inexistente"):
        london_to_utc(date(2025, 3, 30), time(1, 30))  # hora que não existe


def test_full_row_produces_all_records() -> None:
    adapter = FootballDataCsvAdapter(books=("pinnacle", "bet365"))
    batch = adapter.parse_history(csv_body(LIVERPOOL), fetched_at_utc=FETCHED)
    assert batch.rejected == ()
    (fixture,) = batch.fixtures
    kickoff = datetime(2025, 8, 15, 19, 0, tzinfo=UTC)
    assert (fixture.competition_alias, fixture.home_alias, fixture.away_alias) == (
        "E0",
        "Liverpool",
        "Bournemouth",
    )
    assert fixture.kickoff_utc == kickoff

    pre = {(r.book_alias, r.market.kind): r for r in batch.odds}
    assert pre["pinnacle", MarketKind.ONE_X_TWO].odds == (1.28, 6.56, 9.07)
    assert pre["pinnacle", MarketKind.OVER_UNDER].market.line == 2.5
    assert pre["pinnacle", MarketKind.OVER_UNDER].odds == (1.37, 3.26)
    assert pre["pinnacle", MarketKind.ASIAN_HANDICAP].market.line == -1.5
    assert pre["pinnacle", MarketKind.ASIAN_HANDICAP].odds == (1.9, 2.03)
    assert pre["bet365", MarketKind.ONE_X_TWO].odds == (1.3, 6.0, 8.5)
    for record in batch.odds:
        assert record.effective_ts_utc == kickoff - timedelta(hours=1)
        assert record.flags == (QualityFlag.BACKFILL_PROXY_TS,)
        assert not record.is_closing
        assert record.fetched_at_utc == FETCHED

    close = {r.market.kind: r for r in batch.closing}
    assert set(close) == {MarketKind.ONE_X_TWO, MarketKind.OVER_UNDER, MarketKind.ASIAN_HANDICAP}
    assert close[MarketKind.ONE_X_TWO].odds == (1.29, 6.55, 9.75)
    assert close[MarketKind.ASIAN_HANDICAP].market.line == -1.75
    for record in batch.closing:
        assert record.is_closing
        assert record.effective_ts_utc == kickoff  # closing_ts <= kickoff
        assert record.book_alias == "pinnacle"  # bet365 sem colunas de fecho nesta linha

    (result,) = batch.results
    assert (result.home_goals, result.away_goals) == (4, 2)
    assert result.effective_ts_utc == kickoff + timedelta(hours=3)


def test_spanish_row_kickoff_matches_known_local_time() -> None:
    batch = FootballDataCsvAdapter().parse_history(csv_body(REAL_MADRID), fetched_at_utc=FETCHED)
    # 21:00 CEST = 19:00 UTC.
    assert batch.fixtures[0].kickoff_utc == datetime(2025, 8, 19, 19, 0, tzinfo=UTC)
    assert batch.odds[0].market.kind is MarketKind.ONE_X_TWO


def test_upcoming_partial_and_invalid_rows() -> None:
    batch = FootballDataCsvAdapter().parse_history(
        csv_body(UPCOMING, PARTIAL, BAD_DATE, NO_TIME, EMPTY), fetched_at_utc=FETCHED
    )
    assert [f.home_alias for f in batch.fixtures] == ["Arsenal", "Leeds"]
    assert batch.results == ()
    assert batch.closing == ()
    assert {r.market.kind for r in batch.odds if r.fixture.home_alias == "Arsenal"} == {
        MarketKind.ONE_X_TWO,
        MarketKind.OVER_UNDER,
        MarketKind.ASIAN_HANDICAP,
    }
    reasons = [r.reason for r in batch.rejected]
    assert any("odds incompletas" in r for r in reasons)  # PSH e PSA sem PSD
    assert sum("jogo inválido" in r for r in reasons) == 2  # data inválida e hora em falta
    assert len(batch.rejected) == 3


def test_parse_fixtures() -> None:
    report = FootballDataCsvAdapter().parse_fixtures(
        csv_body(LIVERPOOL, NO_TIME), fetched_at_utc=FETCHED
    )
    assert [f.home_alias for f in report.records] == ["Liverpool"]
    assert len(report.rejected) == 1


def test_missing_required_columns_is_payload_error() -> None:
    body = b"Div,Date,HomeTeam,AwayTeam\r\nE0,15/08/2025,Liverpool,Bournemouth\r\n"
    with pytest.raises(SourcePayloadError, match="Time"):
        FootballDataCsvAdapter().parse_history(body, fetched_at_utc=FETCHED)


def test_non_utf8_is_payload_error() -> None:
    with pytest.raises(SourcePayloadError, match="UTF-8"):
        FootballDataCsvAdapter().parse_history(b"\xff\xfe\x00", fetched_at_utc=FETCHED)


def test_classification_and_config() -> None:
    adapter = FootballDataCsvAdapter()
    assert adapter.classify(HttpResponse(200, b"")).kind is ResponseKind.OK
    assert adapter.classify(HttpResponse(429, b"")).kind is ResponseKind.RATE_LIMITED
    assert adapter.classify(HttpResponse(404, b"")).kind is ResponseKind.CLIENT_ERROR
    assert adapter.classify(HttpResponse(502, b"")).kind is ResponseKind.SERVER_ERROR
    assert adapter.quota_observation(HttpResponse(200, b"")) is None
    with pytest.raises(ConfigurationError):
        FootballDataCsvAdapter(books=("unknown",))
    with pytest.raises(ConfigurationError):
        FootballDataCsvAdapter(prematch_lead=timedelta(0))
