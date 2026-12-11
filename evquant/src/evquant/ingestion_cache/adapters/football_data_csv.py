"""Adaptador Football-Data.co.uk (CSV histórico gratuito, sem quota).

Factos confirmados (``notes.txt`` oficial e ficheiro ``mmz4281/2526/E0.csv``, lidos a
2026-12-10):

* URL por época e divisão: ``https://www.football-data.co.uk/mmz4281/{AABB}/{Div}.csv``
  (ex.: ``2526/E0.csv``; também existem ``SP1``, ``I1``, ``D1``, ``F1``, ``P1``).
  O servidor redireciona para ``football-data.co.uk``; o transporte segue redirecionamentos.
* Ficheiro UTF-8 com BOM. Colunas: ``Div, Date, Time, HomeTeam, AwayTeam, FTHG, FTAG, …``.
  ``Date`` aparece como ``dd/mm/yyyy`` (as notas dizem ``dd/mm/yy``: aceitam-se ambos).
* Odds "pre-closing"; as de fecho têm um ``C`` a seguir à abreviatura da casa/Max/Avg
  (ex.: ``B365CH``). Pinnacle: ``PSH/PSD/PSA`` e ``PSCH/PSCD/PSCA``; Over/Under 2,5:
  ``P>2.5``/``P<2.5`` e ``PC>2.5``/``PC<2.5``; Asian handicap: linha da casa ``AHh``
  (fecho ``AHCh``), odds ``PAHH``/``PAHA`` (fecho ``PCAHH``/``PCAHA``).
* "Betting odds for weekend games are collected Friday afternoons, and on Tuesday afternoons
  for midweek games."

Proxies temporais (``BACKFILL_PROXY_TS``), escolhidos para serem conservadores:

* odds pré-fecho: ``effective_ts = kickoff − prematch_lead`` (por omissão 1 h). A recolha real
  foi na tarde de sexta/terça anterior, portanto mais cedo do que o proxy.
* odds de fecho: ``effective_ts = kickoff`` (``closing_ts <= kickoff``).
* resultado: ``effective_ts = kickoff + result_lag`` (por omissão 3 h).

``Time`` está na hora legal de Londres: verificado empiricamente em 2025/26 (Real Madrid–Osasuna
de 19/08/2025, 21:00 CEST, aparece ``20:00``; Bayern–Leipzig de 22/08/2025, 20:30 CEST,
aparece ``19:30``).

# TODO [VERIFY]: o fuso de ``Time`` não está documentado em notes.txt; impacto: kickoff_utc
#   errado em ±1–2 h nas épocas antigas se o critério mudou. Fonte: football-data.co.uk/notes.txt
#   e um jogo de calendário conhecido por época.
# TODO [VERIFY]: épocas anteriores a 2019/20 não têm ``Time`` nem odds de fecho; essas linhas
#   são recusadas (kickoff desconhecido = não há janela causal verificável).
"""

from __future__ import annotations

import csv
import io
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta
from typing import Final
from zoneinfo import ZoneInfo

from pydantic import ValidationError

from evquant.core_contracts.errors import ConfigurationError, SourcePayloadError
from evquant.core_contracts.schemas import (
    MarketKey,
    MarketKind,
    SourceFixtureRecord,
    SourceOddsRecord,
    SourceResultRecord,
)
from evquant.core_contracts.timeutils import backfill_effective_ts, ensure_utc
from evquant.ingestion_cache.ports import (
    HistoryBatch,
    HttpRequest,
    HttpResponse,
    ParseReport,
    QuotaObservation,
    RejectedRow,
    ResponseClass,
    ResponseKind,
)

SOURCE_ID: Final = "football_data"
BASE_URL: Final = "https://www.football-data.co.uk/mmz4281"
KICKOFF_TZ: Final = ZoneInfo("Europe/London")
REQUIRED_COLUMNS: Final = ("Div", "Date", "Time", "HomeTeam", "AwayTeam")
DIVISIONS: Final = ("E0", "SP1", "I1", "D1", "F1", "P1")
OU_LINE: Final = 2.5


@dataclass(frozen=True, slots=True)
class FdBook:
    """Prefixos de colunas de uma casa: 1X2, totais 2,5 e Asian handicap."""

    x12: str
    totals: str
    asian: str

    def columns(self, kind: MarketKind, *, closing: bool) -> tuple[str, ...]:
        c = "C" if closing else ""
        if kind is MarketKind.ONE_X_TWO:
            return (f"{self.x12}{c}H", f"{self.x12}{c}D", f"{self.x12}{c}A")
        if kind is MarketKind.OVER_UNDER:
            return (f"{self.totals}{c}>2.5", f"{self.totals}{c}<2.5")
        return (f"{self.asian}{c}AHH", f"{self.asian}{c}AHA")


# Prefixos confirmados no cabeçalho de 2025/26. As chaves são aliases desta fonte.
BOOKS: Final[Mapping[str, FdBook]] = {
    "pinnacle": FdBook(x12="PS", totals="P", asian="P"),
    "bet365": FdBook(x12="B365", totals="B365", asian="B365"),
    "market_avg": FdBook(x12="Avg", totals="Avg", asian="Avg"),
    "market_max": FdBook(x12="Max", totals="Max", asian="Max"),
}


def season_code(season_start_year: int) -> str:
    """``2025`` → ``"2526"``."""
    if not 1993 <= season_start_year <= 2098:
        raise ConfigurationError(f"época fora do intervalo suportado: {season_start_year}")
    return f"{season_start_year % 100:02d}{(season_start_year + 1) % 100:02d}"


def london_to_utc(day: date, clock: time) -> datetime:
    """Hora legal de Londres → UTC; horas inexistentes/ambíguas (mudança de hora) levantam."""
    local = datetime.combine(day, clock).replace(tzinfo=KICKOFF_TZ, fold=0)
    if local.utcoffset() != local.replace(fold=1).utcoffset():
        raise ValueError(f"hora ambígua ou inexistente (mudança de hora): {day} {clock}")
    return local.astimezone(UTC)


def _parse_date(text: str) -> date:
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(text, fmt).date()
        except ValueError:
            continue
    raise ValueError(f"data inválida: {text!r}")


def _parse_time(text: str) -> time:
    if not text:
        raise ValueError("hora do jogo em falta")
    return datetime.strptime(text, "%H:%M").time()


def _cells(row: Mapping[str, str | None], columns: tuple[str, ...]) -> list[str]:
    return [(row.get(col) or "").strip() for col in columns]


class FootballDataCsvAdapter:
    """``HistorySource`` + ``FixtureSource`` para os CSV por época do Football-Data."""

    def __init__(
        self,
        *,
        books: tuple[str, ...] = ("pinnacle",),
        prematch_lead: timedelta = timedelta(hours=1),
        result_lag: timedelta = timedelta(hours=3),
    ) -> None:
        unknown = sorted(set(books) - set(BOOKS))
        if unknown or not books:
            raise ConfigurationError(f"casas desconhecidas no Football-Data: {unknown or books}")
        if prematch_lead <= timedelta(0) or result_lag <= timedelta(0):
            raise ConfigurationError("prematch_lead e result_lag têm de ser > 0")
        self._books = books
        self._prematch_lead = prematch_lead
        self._result_lag = result_lag

    @property
    def source_id(self) -> str:
        return SOURCE_ID

    # ------------------------------------------------------------------ SourceClient

    def request_cost(self, request: HttpRequest) -> int:
        return 1

    def classify(self, response: HttpResponse) -> ResponseClass:
        if response.status == 200:
            return ResponseClass(ResponseKind.OK)
        if response.status == 429:
            return ResponseClass(ResponseKind.RATE_LIMITED, detail="429")
        if 400 <= response.status < 500:
            return ResponseClass(ResponseKind.CLIENT_ERROR, detail=str(response.status))
        return ResponseClass(ResponseKind.SERVER_ERROR, detail=str(response.status))

    def quota_observation(self, response: HttpResponse) -> QuotaObservation | None:
        return None

    # ------------------------------------------------------------------ HistorySource

    def build_history_request(self, competition_alias: str, season_start_year: int) -> HttpRequest:
        if competition_alias not in DIVISIONS:
            raise ConfigurationError(
                f"divisão {competition_alias!r} fora do âmbito {DIVISIONS} (ligas principais)"
            )
        return HttpRequest(
            url=f"{BASE_URL}/{season_code(season_start_year)}/{competition_alias}.csv"
        )

    def parse_history(self, body: bytes, *, fetched_at_utc: datetime) -> HistoryBatch:
        fetched = ensure_utc(fetched_at_utc, field="fetched_at_utc")
        rows = self._rows(body)
        fixtures: list[SourceFixtureRecord] = []
        odds: list[SourceOddsRecord] = []
        closing: list[SourceOddsRecord] = []
        results: list[SourceResultRecord] = []
        rejected: list[RejectedRow] = []
        for line_no, row in rows:
            locator = f"linha {line_no}"
            try:
                fixture = self._fixture(row)
            except (ValueError, ValidationError) as exc:
                rejected.append(RejectedRow(locator, f"jogo inválido: {exc}"))
                continue
            fixtures.append(fixture)
            result = self._result(row, fixture, fetched, locator, rejected)
            if result is not None:
                results.append(result)
            for book in self._books:
                for kind in (
                    MarketKind.ONE_X_TWO,
                    MarketKind.OVER_UNDER,
                    MarketKind.ASIAN_HANDICAP,
                ):
                    for is_closing in (False, True):
                        record = self._odds(
                            row, fixture, book, kind, is_closing, fetched, locator, rejected
                        )
                        if record is not None:
                            (closing if is_closing else odds).append(record)
        return HistoryBatch(
            fixtures=tuple(fixtures),
            odds=tuple(odds),
            closing=tuple(closing),
            results=tuple(results),
            rejected=tuple(rejected),
        )

    # ------------------------------------------------------------------ FixtureSource

    def parse_fixtures(
        self, body: bytes, *, fetched_at_utc: datetime
    ) -> ParseReport[SourceFixtureRecord]:
        ensure_utc(fetched_at_utc, field="fetched_at_utc")
        records: list[SourceFixtureRecord] = []
        rejected: list[RejectedRow] = []
        for line_no, row in self._rows(body):
            try:
                records.append(self._fixture(row))
            except (ValueError, ValidationError) as exc:
                rejected.append(RejectedRow(f"linha {line_no}", f"jogo inválido: {exc}"))
        return ParseReport(records=tuple(records), rejected=tuple(rejected))

    # ------------------------------------------------------------------ internos

    @staticmethod
    def _rows(body: bytes) -> list[tuple[int, dict[str, str | None]]]:
        try:
            text = body.decode("utf-8-sig")
        except UnicodeDecodeError as exc:
            raise SourcePayloadError(f"CSV não é UTF-8: {exc}") from None
        reader = csv.DictReader(io.StringIO(text, newline=""))
        header = reader.fieldnames or []
        missing = [c for c in REQUIRED_COLUMNS if c not in header]
        if missing:
            raise SourcePayloadError(f"CSV sem colunas obrigatórias: {missing}")
        out: list[tuple[int, dict[str, str | None]]] = []
        for index, row in enumerate(reader, start=2):
            if not any((v or "").strip() for k, v in row.items() if k is not None):
                continue  # linhas vazias (",,,,") no fim dos ficheiros
            out.append((index, {k: v for k, v in row.items() if k is not None}))
        return out

    @staticmethod
    def _fixture(row: Mapping[str, str | None]) -> SourceFixtureRecord:
        div, date_text, time_text, home, away = _cells(row, REQUIRED_COLUMNS)
        kickoff = london_to_utc(_parse_date(date_text), _parse_time(time_text))
        return SourceFixtureRecord(
            source=SOURCE_ID,
            competition_alias=div,
            home_alias=home,
            away_alias=away,
            kickoff_utc=kickoff,
        )

    def _result(
        self,
        row: Mapping[str, str | None],
        fixture: SourceFixtureRecord,
        fetched: datetime,
        locator: str,
        rejected: list[RejectedRow],
    ) -> SourceResultRecord | None:
        home_goals, away_goals = _cells(row, ("FTHG", "FTAG"))
        if not home_goals and not away_goals:
            return None
        try:
            stamp = backfill_effective_ts(fixture.kickoff_utc + self._result_lag)
            return SourceResultRecord(
                fixture=fixture,
                home_goals=int(home_goals),
                away_goals=int(away_goals),
                fetched_at_utc=fetched,
                effective_ts_utc=stamp.effective_ts_utc,
                flags=tuple(stamp.flags),
            )
        except (ValueError, ValidationError) as exc:
            rejected.append(RejectedRow(locator, f"resultado inválido: {exc}"))
            return None

    def _odds(
        self,
        row: Mapping[str, str | None],
        fixture: SourceFixtureRecord,
        book: str,
        kind: MarketKind,
        is_closing: bool,
        fetched: datetime,
        locator: str,
        rejected: list[RejectedRow],
    ) -> SourceOddsRecord | None:
        columns = BOOKS[book].columns(kind, closing=is_closing)
        cells = _cells(row, columns)
        line: float | None = OU_LINE if kind is MarketKind.OVER_UNDER else None
        if not any(cells):
            return None  # casa/mercado não cotado neste jogo (a linha AH é partilhada)
        if kind is MarketKind.ASIAN_HANDICAP:
            (line_text,) = _cells(row, ("AHCh",) if is_closing else ("AHh",))
            cells = [*cells, line_text]
        where = f"{locator} {book} {kind.value}{' fecho' if is_closing else ''}"
        if not all(cells):
            rejected.append(RejectedRow(where, f"odds incompletas em {columns}"))
            return None
        try:
            if kind is MarketKind.ASIAN_HANDICAP:
                line = float(cells[-1])
                cells = cells[:-1]
            prices = tuple(float(c) for c in cells)
            proxy = fixture.kickoff_utc if is_closing else fixture.kickoff_utc - self._prematch_lead
            stamp = backfill_effective_ts(proxy)
            return SourceOddsRecord(
                fixture=fixture,
                market=MarketKey(kind=kind, line=line),
                book_alias=book,
                odds=prices,
                source_ts_utc=None,
                fetched_at_utc=fetched,
                effective_ts_utc=stamp.effective_ts_utc,
                is_closing=is_closing,
                flags=(*stamp.flags,),
            )
        except (ValueError, ValidationError) as exc:
            rejected.append(RejectedRow(where, f"odds inválidas: {exc}"))
            return None
