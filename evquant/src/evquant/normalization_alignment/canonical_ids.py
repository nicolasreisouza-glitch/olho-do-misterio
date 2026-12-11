"""Resolução determinística e versionada de aliases de fonte para ids canónicos.

A tabela vem de configuração (YAML/dict) com a forma::

    version: "2026-12-10"
    competitions:
      eng.premier_league: {football_data: [E0], the_odds_api: [soccer_epl], oddspapi: ["17"]}
    teams:
      eng.arsenal: {football_data: [Arsenal], the_odds_api: [Arsenal]}
    books:
      pinnacle: {football_data: [pinnacle], the_odds_api: [pinnacle], oddspapi: [pinnacle+30]}

Regras (fail-closed):

* Ids canónicos: ``^[a-z0-9][a-z0-9_.-]*$`` (sem ``:``, que separa as partes do ``match_id``).
* Aliases comparados após NFC + ``casefold`` + espaços colapsados; dois aliases que coincidem
  depois de normalizados, na mesma fonte e tipo de entidade, são uma colisão — mesmo que
  apontem para o mesmo id (configuração ambígua não é aceite).
* Alias desconhecido levanta :class:`CanonicalMappingError`; nunca há correspondência
  aproximada. As funções ``*_batch`` recolhem os desconhecidos num relatório em vez de levantar.
* ``AliasTable.digest`` é o ``config_hash`` da tabela: entra no ``config_hash`` das decisões.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Final

import yaml
from pydantic import BaseModel, ConfigDict, StringConstraints, ValidationError

from evquant.core_contracts.errors import CanonicalMappingError, ConfigurationError
from evquant.core_contracts.hashing import config_hash
from evquant.core_contracts.schemas import (
    AvailabilityStatus,
    MatchFixture,
    MatchResult,
    OddsQuote,
    PlayerAvailability,
    PlayerMatchStats,
    SourceContextRecord,
    SourceFixtureRecord,
    SourceOddsRecord,
    SourcePlayerStatsRecord,
    SourceResultRecord,
)
from evquant.core_contracts.timeutils import ensure_utc

CANONICAL_ID_PATTERN: Final = r"^[a-z0-9][a-z0-9_.-]*$"
_WHITESPACE: Final = re.compile(r"\s+")

CanonicalId = Annotated[str, StringConstraints(pattern=CANONICAL_ID_PATTERN)]
SourceId = Annotated[str, StringConstraints(pattern=r"^[a-z0-9_]+$")]
AliasMap = dict[CanonicalId, dict[SourceId, list[str]]]


class EntityKind(StrEnum):
    COMPETITION = "competition"
    TEAM = "team"
    BOOK = "book"


def normalize_alias(text: str) -> str:
    """NFC + ``casefold`` + espaços colapsados; levanta se ficar vazio."""
    norm = _WHITESPACE.sub(" ", unicodedata.normalize("NFC", text).casefold()).strip()
    if not norm:
        raise ConfigurationError(f"alias vazio: {text!r}")
    return norm


class AliasConfig(BaseModel):
    """Forma validada do ficheiro de aliases."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    version: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
    competitions: AliasMap
    teams: AliasMap
    books: AliasMap

    def section(self, kind: EntityKind) -> AliasMap:
        if kind is EntityKind.COMPETITION:
            return self.competitions
        if kind is EntityKind.TEAM:
            return self.teams
        return self.books


@dataclass(frozen=True, slots=True)
class AliasTable:
    """Índice imutável ``(tipo, fonte, alias normalizado) -> id canónico``."""

    version: str
    digest: str
    _index: Mapping[tuple[EntityKind, str, str], str]

    @classmethod
    def from_config(cls, config: AliasConfig) -> AliasTable:
        index: dict[tuple[EntityKind, str, str], str] = {}
        origin: dict[tuple[EntityKind, str, str], str] = {}
        for kind in EntityKind:
            for canonical, by_source in sorted(config.section(kind).items()):
                for source, aliases in sorted(by_source.items()):
                    for alias in aliases:
                        slot = (kind, source, normalize_alias(alias))
                        if slot in index:
                            raise CanonicalMappingError(
                                f"colisão {kind.value}/{source}: {alias!r} já mapeia "
                                f"{index[slot]!r} (via {origin[slot]!r}); agora {canonical!r}"
                            )
                        index[slot] = canonical
                        origin[slot] = alias
        return cls(version=config.version, digest=config_hash(config), _index=index)

    @classmethod
    def from_mapping(cls, data: Mapping[str, object]) -> AliasTable:
        try:
            config = AliasConfig.model_validate(data)
        except ValidationError as exc:
            raise ConfigurationError(f"tabela de aliases inválida: {exc}") from None
        return cls.from_config(config)

    @classmethod
    def from_yaml(cls, text: str) -> AliasTable:
        data = yaml.safe_load(text)
        if not isinstance(data, dict):
            raise ConfigurationError("YAML de aliases: esperado um mapeamento na raiz")
        return cls.from_mapping(data)

    def lookup(self, kind: EntityKind, source: str, alias: str) -> str | None:
        return self._index.get((kind, source, normalize_alias(alias)))

    def resolve(self, kind: EntityKind, source: str, alias: str) -> str:
        found = self.lookup(kind, source, alias)
        if found is None:
            raise CanonicalMappingError(f"{kind.value} desconhecido em {source}: {alias!r}")
        return found

    def __len__(self) -> int:
        return len(self._index)


def match_id(competition_id: str, home_team_id: str, away_team_id: str, kickoff: datetime) -> str:
    """``<competição>:<AAAA-MM-DD em UTC>:<casa>:<fora>`` (determinístico entre fontes).

    A data, e não a hora, entra no id: fontes diferentes publicam o mesmo jogo com minutos de
    diferença; um jogo adiado para outro dia é, corretamente, outro evento.
    """
    for part in (competition_id, home_team_id, away_team_id):
        if re.fullmatch(CANONICAL_ID_PATTERN, part) is None:
            raise CanonicalMappingError(f"id canónico inválido: {part!r}")
    if home_team_id == away_team_id:
        raise CanonicalMappingError(f"casa e fora iguais: {home_team_id!r}")
    day = ensure_utc(kickoff, field="kickoff").date().isoformat()
    return f"{competition_id}:{day}:{home_team_id}:{away_team_id}"


def normalize_fixture(table: AliasTable, record: SourceFixtureRecord) -> MatchFixture:
    """Jogo de fonte → :class:`MatchFixture`; levanta :class:`CanonicalMappingError`."""
    competition = table.resolve(EntityKind.COMPETITION, record.source, record.competition_alias)
    home = table.resolve(EntityKind.TEAM, record.source, record.home_alias)
    away = table.resolve(EntityKind.TEAM, record.source, record.away_alias)
    return MatchFixture(
        match_id=match_id(competition, home, away, record.kickoff_utc),
        competition_id=competition,
        home_team_id=home,
        away_team_id=away,
        kickoff_utc=record.kickoff_utc,
    )


def normalize_odds(
    table: AliasTable,
    record: SourceOddsRecord,
    *,
    source_priority: int,
    ingestion_seq_id: int,
) -> OddsQuote:
    """Cotação de fonte → :class:`OddsQuote` com prioridade e ``ingestion_seq_id`` do snapshot."""
    fixture = normalize_fixture(table, record.fixture)
    return OddsQuote(
        match_id=fixture.match_id,
        kickoff_utc=fixture.kickoff_utc,
        market=record.market,
        book_id=table.resolve(EntityKind.BOOK, record.fixture.source, record.book_alias),
        odds=record.odds,
        source=record.fixture.source,
        source_priority=source_priority,
        ingestion_seq_id=ingestion_seq_id,
        source_ts_utc=record.source_ts_utc,
        fetched_at_utc=record.fetched_at_utc,
        effective_ts_utc=record.effective_ts_utc,
        is_closing=record.is_closing,
        flags=record.flags,
    )


def normalize_result(table: AliasTable, record: SourceResultRecord) -> MatchResult:
    """Resultado de fonte → :class:`MatchResult` (mesmo ``match_id`` do jogo e das odds)."""
    fixture = normalize_fixture(table, record.fixture)
    return MatchResult(
        match_id=fixture.match_id,
        competition_id=fixture.competition_id,
        home_team_id=fixture.home_team_id,
        away_team_id=fixture.away_team_id,
        kickoff_utc=fixture.kickoff_utc,
        effective_ts_utc=record.effective_ts_utc,
        home_goals=record.home_goals,
        away_goals=record.away_goals,
        flags=record.flags,
    )


@dataclass(frozen=True, slots=True)
class Unresolved:
    """Registo não normalizado e o motivo (alias desconhecido)."""

    locator: str
    reason: str


@dataclass(frozen=True, slots=True)
class FixtureBatch:
    fixtures: tuple[MatchFixture, ...]
    unresolved: tuple[Unresolved, ...]


@dataclass(frozen=True, slots=True)
class OddsBatch:
    quotes: tuple[OddsQuote, ...]
    unresolved: tuple[Unresolved, ...]


def _locator(record: SourceFixtureRecord) -> str:
    return (
        f"{record.source}:{record.competition_alias}:{record.home_alias}"
        f"-{record.away_alias}@{record.kickoff_utc.isoformat()}"
    )


def normalize_fixture_batch(
    table: AliasTable, records: Sequence[SourceFixtureRecord]
) -> FixtureBatch:
    """Normaliza um lote; desconhecidos vão para ``unresolved`` e ``match_id`` repetidos com
    dados diferentes levantam (dois jogos não podem partilhar a identidade)."""
    out: dict[str, MatchFixture] = {}
    unresolved: list[Unresolved] = []
    for record in records:
        try:
            fixture = normalize_fixture(table, record)
        except CanonicalMappingError as exc:
            unresolved.append(Unresolved(_locator(record), str(exc)))
            continue
        previous = out.get(fixture.match_id)
        if previous is not None and previous != fixture:
            raise CanonicalMappingError(
                f"match_id {fixture.match_id} com kickoffs diferentes: "
                f"{previous.kickoff_utc.isoformat()} vs {fixture.kickoff_utc.isoformat()}"
            )
        out[fixture.match_id] = fixture
    return FixtureBatch(
        fixtures=tuple(out[k] for k in sorted(out)),
        unresolved=tuple(unresolved),
    )


def normalize_odds_batch(
    table: AliasTable,
    records: Sequence[tuple[SourceOddsRecord, int]],
    priorities: Mapping[str, int],
) -> OddsBatch:
    """Normaliza pares ``(registo, ingestion_seq_id)``; a prioridade vem da fonte do registo.

    Fonte sem prioridade configurada levanta :class:`ConfigurationError` (erro de configuração,
    não de dados).
    """
    quotes: list[OddsQuote] = []
    unresolved: list[Unresolved] = []
    for record, seq_id in records:
        source = record.fixture.source
        if source not in priorities:
            raise ConfigurationError(f"fonte sem prioridade configurada: {source!r}")
        try:
            quotes.append(
                normalize_odds(
                    table,
                    record,
                    source_priority=priorities[source],
                    ingestion_seq_id=seq_id,
                )
            )
        except CanonicalMappingError as exc:
            where = f"{_locator(record.fixture)}/{record.market.kind.value}/{record.book_alias}"
            unresolved.append(Unresolved(where, str(exc)))
    return OddsBatch(quotes=tuple(quotes), unresolved=tuple(unresolved))


@dataclass(frozen=True, slots=True)
class ResultBatch:
    results: tuple[MatchResult, ...]
    unresolved: tuple[Unresolved, ...]


def normalize_result_batch(table: AliasTable, records: Sequence[SourceResultRecord]) -> ResultBatch:
    """Normaliza resultados; aliases desconhecidos vão para ``unresolved``. Dois resultados
    diferentes para o mesmo ``match_id`` levantam :class:`CanonicalMappingError`; o mesmo
    resultado repetido (dois ficheiros ou fontes) fica uma vez, com o ``effective_ts`` mais cedo:
    foi nesse instante que o resultado passou a ser conhecido."""
    out: dict[str, MatchResult] = {}
    unresolved: list[Unresolved] = []
    for record in records:
        try:
            result = normalize_result(table, record)
        except CanonicalMappingError as exc:
            unresolved.append(Unresolved(_locator(record.fixture), str(exc)))
            continue
        previous = out.get(result.match_id)
        if previous is not None:
            if (previous.home_goals, previous.away_goals, previous.kickoff_utc) != (
                result.home_goals,
                result.away_goals,
                result.kickoff_utc,
            ):
                raise CanonicalMappingError(
                    f"{result.match_id}: resultados contraditórios "
                    f"{previous.home_goals}-{previous.away_goals} vs "
                    f"{result.home_goals}-{result.away_goals}"
                )
            if previous.effective_ts_utc <= result.effective_ts_utc:
                continue
        out[result.match_id] = result
    return ResultBatch(results=tuple(out[k] for k in sorted(out)), unresolved=tuple(unresolved))


# --------------------------------------------------------------------------- jogadores


def player_id(source: str, alias: str) -> str:
    """Id canónico de jogador: ``"<fonte>:<id nativo>"`` (sem tabela de aliases: os ids
    nativos são estáveis dentro da fonte e não se cruzam entre fontes)."""
    if not source or not alias.strip():
        raise CanonicalMappingError(f"jogador sem fonte ou id: {source!r}/{alias!r}")
    return f"{source}:{alias.strip()}"


def _team_in_fixture(table: AliasTable, fixture: MatchFixture, source: str, alias: str) -> str:
    team = table.resolve(EntityKind.TEAM, source, alias)
    if team not in (fixture.home_team_id, fixture.away_team_id):
        raise CanonicalMappingError(f"{team} não joga {fixture.match_id}")
    return team


def normalize_availability(table: AliasTable, record: SourceContextRecord) -> PlayerAvailability:
    """Onze/lesão/castigo de fonte → :class:`PlayerAvailability`. Uma ausência sem estado
    explícito é ``OUT`` (a fonte só a publica para quem não vai jogar)."""
    fixture = normalize_fixture(table, record.fixture)
    source = record.fixture.source
    return PlayerAvailability(
        match_id=fixture.match_id,
        team_id=_team_in_fixture(table, fixture, source, record.team_alias),
        player_id=player_id(source, record.player_alias),
        kind=record.kind,
        status=record.status or AvailabilityStatus.OUT,
        kickoff_utc=fixture.kickoff_utc,
        effective_ts_utc=record.effective_ts_utc,
        source=source,
        flags=record.flags,
    )


def normalize_player_stats(
    table: AliasTable, record: SourcePlayerStatsRecord
) -> PlayerMatchStats | None:
    """Estatística de fonte → :class:`PlayerMatchStats`; ``None`` se o jogador não jogou
    (minutos vazios). ``attack_involvement`` = remates + passes para remate, vazio se faltar
    algum dos dois (nunca se assume 0)."""
    if record.minutes is None:
        return None
    fixture = normalize_fixture(table, record.fixture)
    source = record.fixture.source
    involvement = (
        None
        if record.shots_total is None or record.key_passes is None
        else float(record.shots_total + record.key_passes)
    )
    return PlayerMatchStats(
        match_id=fixture.match_id,
        team_id=_team_in_fixture(table, fixture, source, record.team_alias),
        player_id=player_id(source, record.player_alias),
        kickoff_utc=fixture.kickoff_utc,
        effective_ts_utc=record.effective_ts_utc,
        source=source,
        minutes=record.minutes,
        attack_involvement=involvement,
        flags=record.flags,
    )
