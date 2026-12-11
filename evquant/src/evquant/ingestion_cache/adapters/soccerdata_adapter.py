"""Adaptador soccerdata → Understat (npxG por jogo e equipa).

Factos confirmados no código-fonte de ``soccerdata`` 2026.43.0 (wheel oficial do PyPI,
``soccerdata/understat.py``, lido a 2026-12-11; o pacote **não** é dependência do projeto):

* ``soccerdata.Understat(leagues=None, seasons=None, proxy=None, no_cache=..., no_store=...,
  data_dir=...)``.
* ``Understat.read_team_match_stats(force_cache=False)`` devolve um ``DataFrame`` indexado por
  ``[league, season, game]`` com as colunas ``league_id, season_id, game_id, date, home_team_id,
  away_team_id, home_team, away_team, away_team_code, home_team_code`` e, por lado
  (``home_``/``away_``): ``points, expected_points, goals, xg, np_xg, np_xg_difference, ppda,
  deep_completions``. Só inclui jogos já disputados (vêm do histórico de cada equipa).
* ``home_np_xg`` é o npxG da equipa da casa e ``away_np_xg`` o da visitante (``npxG`` do
  Understat por equipa). ``date`` é convertido com ``format="%Y-%m-%d %H:%M:%S"``, sem fuso.
* O Understat não publica xGOT: ``xgot_*`` ficam ``None`` (``XGOT_MISSING`` no modelo).

Proxy temporal (``BACKFILL_PROXY_TS``): o xG de um jogo só é elegível a partir de
``kickoff + availability_lag`` (por omissão 24 h), conservador perante o atraso real de
publicação e o erro de fuso.

# TODO [VERIFY]: fuso de ``date`` no Understat (o soccerdata não o indica); impacto: kickoff
#   desviado de ±1–2 h (o atraso de 24 h cobre o erro na causalidade). ``source_timezone`` é
#   obrigatório e explícito. Fonte: comparar 3 jogos com horários oficiais da liga.
# TODO [VERIFY]: assinaturas na versão de soccerdata efetivamente instalada (podem mudar entre
#   versões); impacto: a casca ``read_understat_rows`` falha em vez de ler colunas erradas,
#   porque o parser exige exatamente as colunas acima. Fonte: ``help(soccerdata.Understat)``.
# TODO [VERIFY]: atraso real entre o fim do jogo e o npxG no Understat; impacto: elegibilidade
#   as-of (24 h por omissão). Fonte: observação de 2–3 jornadas.
"""

from __future__ import annotations

import importlib
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Final, Protocol
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pydantic import ValidationError

from evquant.core_contracts.errors import CausalityViolationError, ConfigurationError
from evquant.core_contracts.schemas import SourceFixtureRecord, TeamMatchXg
from evquant.core_contracts.timeutils import backfill_effective_ts
from evquant.ingestion_cache.ports import ParseReport, RejectedRow

SOURCE_ID: Final = "understat"
REQUIRED_COLUMNS: Final = frozenset(
    {
        "league",
        "season",
        "game_id",
        "date",
        "home_team",
        "away_team",
        "home_np_xg",
        "away_np_xg",
    }
)


@dataclass(frozen=True, slots=True)
class UnderstatConfig:
    source_timezone: str
    availability_lag: timedelta = timedelta(hours=24)

    def __post_init__(self) -> None:
        try:
            ZoneInfo(self.source_timezone)
        except (ZoneInfoNotFoundError, ValueError):
            raise ConfigurationError(f"fuso desconhecido: {self.source_timezone!r}") from None
        if self.availability_lag <= timedelta(0):
            raise ConfigurationError(f"availability_lag tem de ser > 0: {self.availability_lag}")


@dataclass(frozen=True, slots=True)
class UnderstatMatch:
    """Um jogo lido: o jogo na forma da fonte (aliases) e as duas linhas npxG."""

    fixture: SourceFixtureRecord
    home: TeamMatchXg
    away: TeamMatchXg


def _missing(value: object) -> bool:
    # ``None``, NaN e NaT (pandas devolve NaT/None em ``to_dict``): ``x != x`` só é verdade aí.
    return value is None or value != value


def _metric(row: Mapping[str, object], column: str) -> float | None:
    value = row[column]
    if _missing(value):
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{column}: valor não numérico {value!r}")
    number = float(value)
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{column}: valor fora do domínio {value!r}")
    return number


def _text(row: Mapping[str, object], column: str) -> str:
    value = row[column]
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{column}: texto em falta ({value!r})")
    return value.strip()


def parse_team_match_stats(
    rows: Sequence[Mapping[str, object]], *, config: UnderstatConfig
) -> ParseReport[UnderstatMatch]:
    """Linhas de ``read_team_match_stats().reset_index()`` → jogos com npxG (puro).

    ``match_id`` = ``"understat:<game_id>"`` (o id canónico resolve-se mais tarde). Linhas sem
    ``home_np_xg``/``away_np_xg`` mantêm-se com ``None`` (``XG_MISSING`` no modelo).
    """
    zone = ZoneInfo(config.source_timezone)
    out: list[UnderstatMatch] = []
    rejected: list[RejectedRow] = []
    for index, row in enumerate(rows):
        absent = REQUIRED_COLUMNS - set(row)
        if absent:
            raise ConfigurationError(f"colunas em falta no soccerdata: {sorted(absent)}")
        where = f"linha #{index}"
        try:
            game = row["game_id"]
            if isinstance(game, bool) or not isinstance(game, int | str) or _missing(game):
                raise ValueError(f"game_id inválido: {game!r}")
            where = f"jogo {game}"
            raw_date = row["date"]
            if not isinstance(raw_date, datetime) or _missing(raw_date):
                raise ValueError(f"date inválida: {raw_date!r}")
            if raw_date.tzinfo is not None:
                raise ValueError("date com fuso inesperado (o soccerdata devolve sem fuso)")
            kickoff = raw_date.replace(tzinfo=zone)
            stamp = backfill_effective_ts(kickoff + config.availability_lag)
            home_name, away_name = _text(row, "home_team"), _text(row, "away_team")
            league = _text(row, "league")
            home_xg, away_xg = _metric(row, "home_np_xg"), _metric(row, "away_np_xg")
            fixture = SourceFixtureRecord(
                source=SOURCE_ID,
                source_event_id=str(game),
                competition_alias=league,
                home_alias=home_name,
                away_alias=away_name,
                kickoff_utc=kickoff,
            )
            flags = tuple(stamp.flags)
            match_id = f"{SOURCE_ID}:{game}"
            home = TeamMatchXg(
                match_id=match_id,
                team_id=home_name,
                opponent_id=away_name,
                is_home=True,
                kickoff_utc=kickoff,
                effective_ts_utc=stamp.effective_ts_utc,
                source=SOURCE_ID,
                npxg_for=home_xg,
                npxg_against=away_xg,
                flags=flags,
            )
            away = TeamMatchXg(
                match_id=match_id,
                team_id=away_name,
                opponent_id=home_name,
                is_home=False,
                kickoff_utc=kickoff,
                effective_ts_utc=stamp.effective_ts_utc,
                source=SOURCE_ID,
                npxg_for=away_xg,
                npxg_against=home_xg,
                flags=flags,
            )
        except (ValueError, ValidationError, CausalityViolationError) as exc:
            rejected.append(RejectedRow(where, str(exc)))
            continue
        out.append(UnderstatMatch(fixture, home, away))
    return ParseReport(records=tuple(out), rejected=tuple(rejected))


def canonical_xg_rows(
    matches: Sequence[UnderstatMatch],
    *,
    team_ids: Mapping[str, str],
    match_ids: Mapping[str, str],
) -> tuple[tuple[TeamMatchXg, ...], tuple[RejectedRow, ...]]:
    """Troca aliases por ids canónicos (``team_ids``: alias → id; ``match_ids``: id da fonte →
    id canónico). Jogos ou equipas sem mapeamento são recusados (nunca adivinhados)."""
    out: list[TeamMatchXg] = []
    rejected: list[RejectedRow] = []
    for match in matches:
        source_id = match.fixture.source_event_id or ""
        canonical = match_ids.get(source_id)
        home = team_ids.get(match.fixture.home_alias)
        away = team_ids.get(match.fixture.away_alias)
        if canonical is None or home is None or away is None:
            rejected.append(RejectedRow(f"jogo {source_id}", "jogo ou equipa sem id canónico"))
            continue
        for row, team, rival in ((match.home, home, away), (match.away, away, home)):
            out.append(
                row.model_copy(
                    update={"match_id": canonical, "team_id": team, "opponent_id": rival}
                )
            )
    return tuple(out), tuple(rejected)


class _RecordsFrame(Protocol):
    def reset_index(self) -> _RecordsFrame:
        """``DataFrame.reset_index``."""

    def to_dict(self, orient: str) -> list[dict[str, object]]:
        """``DataFrame.to_dict(orient="records")``."""


class UnderstatReader(Protocol):
    def read_team_match_stats(self, force_cache: bool = False) -> _RecordsFrame:
        """``soccerdata.Understat.read_team_match_stats``."""


def understat_reader(
    leagues: Sequence[str],
    seasons: Sequence[str],
    *,
    import_module: Callable[[str], Any] = importlib.import_module,
) -> UnderstatReader:
    """Casca: instancia ``soccerdata.Understat`` (import tardio; faz rede e cache em disco).
    ``import_module`` existe para os testes substituírem o import sem tocar no módulo global."""
    try:
        module = import_module("soccerdata")
    except ImportError:
        raise ConfigurationError("soccerdata não instalado: pip install 'evquant[xg]'") from None
    reader: UnderstatReader = module.Understat(leagues=list(leagues), seasons=list(seasons))
    return reader


def read_understat_rows(
    reader: UnderstatReader, *, force_cache: bool = False
) -> list[dict[str, object]]:
    """Casca: lê o DataFrame e devolve registos simples para :func:`parse_team_match_stats`."""
    return reader.read_team_match_stats(force_cache=force_cache).reset_index().to_dict("records")
