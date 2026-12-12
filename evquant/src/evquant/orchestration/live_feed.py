"""Feed ao vivo a partir do cache SQLite (casca): snapshots → registos → ``mesa-feed/3``.

Para um instante de decisão ``t`` só entram recolhas com ``fetched_at <= t`` (o join as-of do
gerador faz o resto: ``effective_ts <= t < kickoff``).

* Football-Data: o último CSV de cada liga/época visto até ``t`` → resultados (modelo) e odds
  Pinnacle de jogos já disputados (desempenho OOS). Só jogos com ``kickoff <= t``.
* The Odds API: **todas** as recolhas de ``/odds`` até ``t`` (também as repetidas, que confirmam
  que a cotação continuava atual) → histórico para o as-of e para os movimentos de linha.
  O kickoff de cada evento é o da recolha mais recente que o traz (``/events`` ou ``/odds``):
  um jogo remarcado no mesmo dia não pode ter dois kickoffs na mesma chave.
* API-Football (se houver dados): ausências e onzes → ``ContextData.availability``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from pydantic import ValidationError

from evquant.core_contracts.errors import CanonicalMappingError, SourcePayloadError
from evquant.core_contracts.schemas import (
    PlayerAvailability,
    SourceContextRecord,
    SourceFixtureRecord,
    SourceOddsRecord,
    SourceResultRecord,
)
from evquant.core_contracts.timeutils import ensure_utc
from evquant.ingestion_cache.adapters.api_football import SOURCE_ID as API_FOOTBALL
from evquant.ingestion_cache.adapters.football_data_csv import SOURCE_ID as FOOTBALL_DATA
from evquant.ingestion_cache.adapters.the_odds_api import SOURCE_ID as THE_ODDS_API
from evquant.ingestion_cache.ports import HistoryBatch, RejectedRow
from evquant.ingestion_cache.sqlite_store import Observation, SqliteStore
from evquant.normalization_alignment.canonical_ids import (
    AliasConfig,
    EntityKind,
    normalize_availability,
)
from evquant.orchestration.aliases import AugmentedAliases, augment_aliases, config_needs
from evquant.orchestration.settings import OrchestratorSettings
from evquant.orchestration.sources import (
    FD_BOOKS,
    Sources,
    api_football_season,
    apif_fixtures_request,
    apif_url,
    events_request,
    fd_request,
    fd_seasons,
    odds_url_prefix,
)
from evquant.presentation_alerts.feed import (
    ContextData,
    ContextSettings,
    FeedBuild,
    GeneratorConfig,
    ModelSettings,
    feed_to_csv,
    feed_to_json,
    generate_feed_from_history,
    read_venues,
)


@dataclass(frozen=True, slots=True)
class LiveInputs:
    batch: HistoryBatch
    odds_fixtures: tuple[SourceFixtureRecord, ...]
    context_records: tuple[SourceContextRecord, ...]
    notes: tuple[str, ...]


def _observations_until(
    store: SqliteStore, source: str, keys: Sequence[str], t: datetime
) -> list[Observation]:
    out = [o for key in keys for o in store.observations(source, key, until_utc=t)]
    out.sort(key=lambda o: o.fetch_id)
    return out


def _with_fixture(record: SourceOddsRecord, fixture: SourceFixtureRecord) -> SourceOddsRecord:
    if record.fixture == fixture:
        return record
    return SourceOddsRecord(
        fixture=fixture,
        market=record.market,
        book_alias=record.book_alias,
        odds=record.odds,
        source_ts_utc=record.source_ts_utc,
        fetched_at_utc=record.fetched_at_utc,
        effective_ts_utc=record.effective_ts_utc,
        is_closing=record.is_closing,
        flags=record.flags,
    )


def _event_key(fixture: SourceFixtureRecord) -> str:
    """Identidade do evento na fonte (a The Odds API traz sempre ``id``; sem ele, as equipas)."""
    if fixture.source_event_id is not None:
        return fixture.source_event_id
    return f"{fixture.home_alias}|{fixture.away_alias}"


def _football_data(
    store: SqliteStore, settings: OrchestratorSettings, sources: Sources, t: datetime
) -> tuple[list[SourceFixtureRecord], list[SourceOddsRecord], list[SourceResultRecord], list[str]]:
    fixtures: list[SourceFixtureRecord] = []
    odds: list[SourceOddsRecord] = []
    results: list[SourceResultRecord] = []
    notes: list[str] = []
    if not settings.football_data.enabled:
        return fixtures, odds, results, notes
    for league in settings.leagues:
        if league.football_data is None:
            continue
        for season in fd_seasons(settings, t.date()):
            key = fd_request(sources, league, season).request_key()
            seen = store.observations(FOOTBALL_DATA, key, until_utc=t)
            if not seen:
                notes.append(f"sem CSV {league.football_data} {season} em cache")
                continue
            last = seen[-1]
            body = store.snapshot(last.snapshot_seq_id).body
            try:
                part = sources.football_data.parse_history(body, fetched_at_utc=last.fetched_at_utc)
            except SourcePayloadError as exc:
                notes.append(f"CSV {league.football_data} {season} ilegível: {exc}")
                continue
            fixtures.extend(f for f in part.fixtures if f.kickoff_utc <= t)
            odds.extend(o for o in part.odds if o.fixture.kickoff_utc <= t)
            results.extend(part.results)
    return fixtures, odds, results, notes


def _the_odds_api(
    store: SqliteStore, settings: OrchestratorSettings, sources: Sources, t: datetime
) -> tuple[list[SourceFixtureRecord], list[SourceOddsRecord], list[RejectedRow], list[str]]:
    fixtures: list[SourceFixtureRecord] = []
    odds: list[SourceOddsRecord] = []
    rejected: list[RejectedRow] = []
    notes: list[str] = []
    adapter = sources.odds
    for league in settings.leagues:
        sport = league.the_odds_api
        if sport is None:
            continue
        latest: dict[str, tuple[int, SourceFixtureRecord]] = {}
        listed: set[str] = set()
        parsed: list[SourceOddsRecord] = []
        events_key = events_request(sources, sport).request_key()
        events = store.observations(THE_ODDS_API, events_key, until_utc=t)
        if events:
            last = events[-1]
            body = store.snapshot(last.snapshot_seq_id).body
            try:
                report = adapter.parse_fixtures(body, fetched_at_utc=last.fetched_at_utc)
            except SourcePayloadError as exc:
                notes.append(f"calendário {sport} ilegível: {exc}")
            else:
                rejected.extend(report.rejected)
                for listed_fixture in report.records:
                    latest[_event_key(listed_fixture)] = (last.fetch_id, listed_fixture)
                    listed.add(_event_key(listed_fixture))
        odds_keys = store.request_keys(THE_ODDS_API, odds_url_prefix(sport))
        observations = _observations_until(store, THE_ODDS_API, odds_keys, t)
        for obs in observations:
            body = store.snapshot(obs.snapshot_seq_id).body
            try:
                report_odds = adapter.parse_odds(body, fetched_at_utc=obs.fetched_at_utc)
            except SourcePayloadError as exc:
                notes.append(f"odds {sport} ilegíveis: {exc}")
                continue
            rejected.extend(report_odds.rejected)
            parsed.extend(report_odds.records)
            for quote in report_odds.records:
                event = _event_key(quote.fixture)
                previous = latest.get(event)
                if previous is None or previous[0] <= obs.fetch_id:
                    latest[event] = (obs.fetch_id, quote.fixture)
        if observations:
            listed.update(
                _event_key(r.fixture)
                for r in parsed
                if r.fetched_at_utc == observations[-1].fetched_at_utc
            )
        for event in sorted(listed):
            fixture = latest[event][1]
            if fixture.kickoff_utc > t:
                fixtures.append(fixture)
        for quote in parsed:
            canonical = latest[_event_key(quote.fixture)][1]
            try:
                odds.append(_with_fixture(quote, canonical))
            except ValidationError as exc:
                rejected.append(RejectedRow(f"{sport}/{quote.book_alias}", str(exc)[:200]))
        if not observations:
            notes.append(f"sem odds de {sport} em cache")
    return fixtures, odds, rejected, notes


def _api_football(
    store: SqliteStore, settings: OrchestratorSettings, sources: Sources, t: datetime
) -> tuple[list[SourceContextRecord], list[RejectedRow]]:
    records: list[SourceContextRecord] = []
    rejected: list[RejectedRow] = []
    adapter = sources.api_football
    season = api_football_season(settings, t.date())
    by_id: dict[str, SourceFixtureRecord] = {}
    for league in settings.leagues:
        if league.api_football is None:
            continue
        key = apif_fixtures_request(sources, league, season).request_key()
        seen = store.observations(API_FOOTBALL, key, until_utc=t)
        if not seen:
            continue
        body = store.snapshot(seen[-1].snapshot_seq_id).body
        try:
            report = adapter.parse_fixtures(body, fetched_at_utc=seen[-1].fetched_at_utc)
        except SourcePayloadError:
            continue
        by_id.update({f.source_event_id: f for f in report.records if f.source_event_id})
    if not by_id:
        return records, rejected
    for key in store.request_keys(API_FOOTBALL, apif_url("injuries")):
        seen = store.observations(API_FOOTBALL, key, until_utc=t)
        if not seen:
            continue
        body = store.snapshot(seen[-1].snapshot_seq_id).body
        try:
            injuries = adapter.parse_context(
                body, fetched_at_utc=seen[-1].fetched_at_utc, fixtures=by_id
            )
        except SourcePayloadError:
            continue
        records.extend(injuries.records)
        rejected.extend(injuries.rejected)
    for key in store.request_keys(API_FOOTBALL, apif_url("fixtures/lineups")):
        fixture_id = parse_qs(urlsplit(key).query).get("fixture", [""])[0]
        fixture = by_id.get(fixture_id)
        seen = store.observations(API_FOOTBALL, key, until_utc=t)
        if fixture is None or not seen:
            continue
        body = store.snapshot(seen[-1].snapshot_seq_id).body
        try:
            lineups = adapter.parse_lineups(
                body, fixture=fixture, fetched_at_utc=seen[-1].fetched_at_utc
            )
        except SourcePayloadError:
            continue
        records.extend(lineups.records)
        rejected.extend(lineups.rejected)
    return records, rejected


def gather_inputs(
    store: SqliteStore, settings: OrchestratorSettings, sources: Sources, generated_at: datetime
) -> LiveInputs:
    t = ensure_utc(generated_at, field="generated_at")
    fd_fixtures, fd_odds, fd_results, fd_notes = _football_data(store, settings, sources, t)
    toa_fixtures, toa_odds, toa_rejected, toa_notes = _the_odds_api(store, settings, sources, t)
    context, apif_rejected = _api_football(store, settings, sources, t)
    batch = HistoryBatch(
        fixtures=tuple(fd_fixtures + toa_fixtures),
        odds=tuple(fd_odds + toa_odds),
        closing=(),
        results=tuple(fd_results),
        rejected=tuple(toa_rejected + apif_rejected),
    )
    all_toa = tuple(toa_fixtures) + tuple(o.fixture for o in toa_odds)
    return LiveInputs(
        batch=batch,
        odds_fixtures=all_toa,
        context_records=tuple(context),
        notes=tuple(fd_notes + toa_notes),
    )


def aliases_for(
    settings: OrchestratorSettings, config: AliasConfig, inputs: LiveInputs
) -> AugmentedAliases:
    needs = config_needs(
        (
            (lg.competition_id, lg.the_odds_api, lg.football_data, lg.api_football)
            for lg in settings.leagues
        ),
        odds_books=settings.the_odds_api.books(),
        football_data_books=FD_BOOKS,
    )
    return augment_aliases(
        config, needs, inputs.odds_fixtures, provisional_teams=settings.feed.provisional_teams
    )


@dataclass(frozen=True, slots=True)
class LiveFeed:
    build: FeedBuild
    aliases: AugmentedAliases
    inputs: LiveInputs
    availability: int


def build_live_feed(
    store: SqliteStore,
    settings: OrchestratorSettings,
    sources: Sources,
    alias_config: AliasConfig,
    generated_at: datetime,
) -> LiveFeed:
    inputs = gather_inputs(store, settings, sources, generated_at)
    aliases = aliases_for(settings, alias_config, inputs)
    table = aliases.table
    availability: list[PlayerAvailability] = []
    for record in inputs.context_records:
        try:
            availability.append(normalize_availability(table, record))
        except CanonicalMappingError:
            continue
    odds_cfg = settings.the_odds_api
    config = GeneratorConfig(
        sharp_book=table.resolve(EntityKind.BOOK, THE_ODDS_API, odds_cfg.sharp_book),
        target_books=tuple(
            table.resolve(EntityKind.BOOK, THE_ODDS_API, b) for b in odds_cfg.target_books
        ),
        max_staleness=settings.feed.max_staleness,
        model=ModelSettings() if settings.feed.model else None,
        context=ContextSettings() if settings.feed.context else None,
    )
    venues = None
    if settings.feed.venues_path is not None:
        venues = read_venues(settings.feed.venues_path)
    build = generate_feed_from_history(
        inputs.batch,
        table,
        generated_at_utc=generated_at,
        config=config,
        context_data=ContextData(venues=venues, availability=tuple(availability)),
    )
    return LiveFeed(build=build, aliases=aliases, inputs=inputs, availability=len(availability))


def write_text_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_feed(build: FeedBuild, json_path: Path, csv_path: Path | None) -> None:
    """Escrita atómica (o servidor da Mesa relê o ficheiro em cada pedido: nunca vê meio feed)."""
    write_text_atomic(json_path, feed_to_json(build.feed) + "\n")
    if csv_path is not None:
        write_text_atomic(csv_path, feed_to_csv(build.feed))
