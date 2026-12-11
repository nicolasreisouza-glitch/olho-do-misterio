"""Contrato ``mesa-feed/1``: exportação/validação em JSON e CSV e gerador a partir de históricos.

JSON
    :func:`feed_to_json` escreve JSON canónico (chaves ordenadas, timestamps UTC de largura fixa
    ``YYYY-MM-DDTHH:MM:SS.ffffffZ``); :func:`read_feed_json` valida o ficheiro inteiro (estrito:
    o produtor somos nós, qualquer erro recusa o feed).

CSV (formato próprio do evquant, uma linha por cotação)
    Cabeçalho :data:`FEED_CSV_COLUMNS`. Os campos do feed, do jogo e do mercado repetem-se em
    cada linha; listas (``outcomes``, ``odds``, probabilidades, flags) vão numa célula separadas
    por ``|``; reais com ``repr`` (ida e volta sem perdas). :func:`read_feed_csv` recusa por
    linha/mercado com relatório (:class:`FeedImport`) e só recusa o ficheiro inteiro se o
    cabeçalho ou os campos do feed forem inválidos.

Causalidade (as duas leituras): ``kickoff > generated_at`` e ``effective_ts <= generated_at``
para todas as cotações; uma violação levanta :class:`CausalityViolationError` e nunca é tratada
como "linha recusada" (um feed com look-ahead está avariado, não mal formatado).

Gerador histórico (:func:`generate_feed_from_history`)
    Reproduz o feed que existiria num instante ``generated_at_utc`` a partir dos CSV do
    Football-Data: só odds pré-fecho (o fecho nunca entra em decisões), seleção as-of por casa,
    de-vigging da referência sharp e ``p_used = p_market_fair`` com ``MODEL_MISSING`` (sem modelo
    no Marco 1). Os timestamps das odds são os proxies documentados do adaptador
    (``BACKFILL_PROXY_TS``), por isso só entram jogos com ``kickoff − prematch_lead <=
    generated_at < kickoff``.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from evquant.core_contracts.errors import FeedFormatError
from evquant.core_contracts.hashing import canonical_json, config_hash
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import (
    MESA_FEED_VERSION,
    DevigMethodName,
    FeedMarket,
    FeedMatch,
    FeedQuote,
    MarketKey,
    MarketKind,
    MesaFeed,
    OddsQuote,
    ProbabilitySource,
    SourceFixtureRecord,
)
from evquant.core_contracts.timeutils import ensure_utc, from_db_text, to_db_text
from evquant.ingestion_cache.adapters.football_data_csv import FootballDataCsvAdapter
from evquant.ingestion_cache.ports import HistoryBatch, RejectedRow
from evquant.modeling_calibration.devig import devig
from evquant.normalization_alignment.asof import AsOfKey, AsOfStatus, asof_select
from evquant.normalization_alignment.canonical_ids import (
    AliasTable,
    normalize_fixture,
    normalize_fixture_batch,
    normalize_odds_batch,
)

FEED_CSV_COLUMNS: Final = (
    "schema_version",
    "generated_at_utc",
    "model_version",
    "config_hash",
    "match_id",
    "competition",
    "home",
    "away",
    "kickoff_utc",
    "market",
    "line",
    "outcomes",
    "devig_method",
    "p_market_fair",
    "p_model",
    "market_model_version",
    "p_used",
    "p_source",
    "market_flags",
    "role",
    "book",
    "odds",
    "source_ts_utc",
    "fetched_at_utc",
    "effective_ts_utc",
    "quote_flags",
)
_FEED_FIELDS: Final = FEED_CSV_COLUMNS[:4]
_MATCH_FIELDS: Final = FEED_CSV_COLUMNS[4:9]
_MARKET_FIELDS: Final = FEED_CSV_COLUMNS[9:19]
LIST_SEPARATOR: Final = "|"
_DEVIG_METHODS: Final[dict[str, DevigMethodName]] = {
    "shin": "shin",
    "power": "power",
    "multiplicative": "multiplicative",
}
GENERATOR_ID: Final = "football_data_history/1"
MARKET_FAIR_MODEL: Final = "market-fair/1"


# --------------------------------------------------------------------------- JSON


def feed_to_json(feed: MesaFeed) -> str:
    """JSON canónico do feed (determinístico byte a byte)."""
    return canonical_json(feed)


def read_feed_json(text: str | bytes) -> MesaFeed:
    """Valida um feed JSON inteiro; :class:`FeedFormatError` se não for ``mesa-feed/1`` válido."""
    try:
        return MesaFeed.model_validate_json(text)
    except ValidationError as exc:
        raise FeedFormatError(f"mesa-feed/1 inválido: {exc}") from None


# --------------------------------------------------------------------------- CSV


def _fmt_float(value: float | None) -> str:
    return "" if value is None else repr(float(value))


def _fmt_floats(values: Sequence[float] | None) -> str:
    return "" if values is None else LIST_SEPARATOR.join(repr(float(v)) for v in values)


def _fmt_ts(value: datetime | None) -> str:
    return "" if value is None else to_db_text(value)


def feed_to_csv(feed: MesaFeed) -> str:
    """CSV ``mesa-feed/1``: uma linha por cotação (sharp primeiro, depois as casas alvo)."""
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FEED_CSV_COLUMNS)
    head = [
        feed.schema_version,
        _fmt_ts(feed.generated_at_utc),
        feed.model_version,
        feed.config_hash,
    ]
    for match in feed.matches:
        match_cells = [match.match_id, match.competition, match.home, match.away]
        match_cells.append(_fmt_ts(match.kickoff_utc))
        for market in match.markets:
            market_cells = [
                market.market.value,
                _fmt_float(market.line),
                LIST_SEPARATOR.join(market.outcomes),
                market.devig_method,
                _fmt_floats(market.p_market_fair),
                _fmt_floats(market.p_model),
                market.model_version or "",
                _fmt_floats(market.p_used),
                market.p_source.value,
                LIST_SEPARATOR.join(f.value for f in market.flags),
            ]
            for role, quote in (("sharp", market.sharp), *(("target", t) for t in market.targets)):
                writer.writerow(
                    [
                        *head,
                        *match_cells,
                        *market_cells,
                        role,
                        quote.book,
                        _fmt_floats(quote.odds),
                        _fmt_ts(quote.source_ts_utc),
                        _fmt_ts(quote.fetched_at_utc),
                        _fmt_ts(quote.effective_ts_utc),
                        LIST_SEPARATOR.join(f.value for f in quote.flags),
                    ]
                )
    return out.getvalue()


@dataclass(frozen=True, slots=True)
class FeedImport:
    """Resultado de uma importação tolerante: o feed com o que é válido e o que foi recusado."""

    feed: MesaFeed
    rejected: tuple[RejectedRow, ...]
    rows_read: int


@dataclass(frozen=True, slots=True)
class _Row:
    line_no: int
    cells: Mapping[str, str]
    quote: FeedQuote


def _split(text: str) -> list[str]:
    return [] if text == "" else text.split(LIST_SEPARATOR)


# Decimal simples com expoente opcional (o que ``repr(float)`` escreve). ``float()`` aceitaria
# também "inf", "1_000" ou espaços; o contrato não. Espelhado em ``app/quant.js``.
_NUMBER = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def _number(text: str, name: str) -> float:
    if not _NUMBER.fullmatch(text):
        raise ValueError(f"{name}: número inválido {text!r}")
    return float(text)


def _floats(text: str, name: str) -> tuple[float, ...]:
    try:
        values = tuple(_number(v, name) for v in _split(text))
    except ValueError:
        raise ValueError(f"{name}: lista numérica inválida {text!r}") from None
    if any(not math.isfinite(v) for v in values):
        raise ValueError(f"{name}: valores não finitos em {text!r}")
    return values


def _finite(value: float) -> float:
    if not math.isfinite(value):
        raise ValueError(f"valor não finito: {value!r}")
    return value


def _required_ts(text: str, name: str) -> datetime:
    value = _ts(text, name)
    if value is None:
        raise ValueError(f"{name} vazio")
    return value


def _ts(text: str, name: str) -> datetime | None:
    if text == "":
        return None
    try:
        return from_db_text(text)
    except ValueError:
        raise ValueError(
            f"{name}: timestamp {text!r} fora do formato YYYY-MM-DDTHH:MM:SS.ffffffZ"
        ) from None


def _lines(rows: Sequence[_Row]) -> str:
    numbers = ", ".join(str(r.line_no) for r in rows)
    return f"linha {numbers}" if len(rows) == 1 else f"linhas {numbers}"


def _short(exc: ValidationError | ValueError) -> str:
    if isinstance(exc, ValidationError):
        return "; ".join(
            f"{'.'.join(str(part) for part in e['loc'])}: {e['msg']}" if e["loc"] else e["msg"]
            for e in exc.errors()
        )
    return str(exc)


def read_feed_csv(text: str) -> FeedImport:
    """Lê um CSV ``mesa-feed/1`` recusando por linha/mercado (relatório em ``rejected``)."""
    reader = csv.DictReader(io.StringIO(text.removeprefix("﻿"), newline=""))
    try:
        header = tuple(reader.fieldnames or ())
        missing = [c for c in FEED_CSV_COLUMNS if c not in header]
        if missing:
            raise FeedFormatError(f"CSV mesa-feed/1 sem colunas: {missing}")
        raw = [
            (number, {k: (v or "").strip() for k, v in row.items() if k is not None})
            for number, row in enumerate(reader, start=2)
        ]
    except csv.Error as exc:  # p. ex. campo acima de csv.field_size_limit()
        raise FeedFormatError(f"CSV ilegível: {exc}") from None
    raw = [(n, r) for n, r in raw if any(r.values())]
    if not raw:
        raise FeedFormatError("CSV mesa-feed/1 sem linhas: os campos do feed vêm em cada linha")
    head = {tuple(r[c] for c in _FEED_FIELDS) for _, r in raw}
    if len(head) != 1:
        raise FeedFormatError(f"campos do feed diferentes entre linhas: {sorted(head)}")
    ((version, generated_text, model_version, feed_hash),) = head
    if version != MESA_FEED_VERSION:
        raise FeedFormatError(f"schema_version {version!r} ≠ {MESA_FEED_VERSION!r}")
    try:
        generated = _ts(generated_text, "generated_at_utc")
    except ValueError as exc:
        raise FeedFormatError(str(exc)) from None
    if generated is None:
        raise FeedFormatError("generated_at_utc vazio")

    rejected: list[tuple[int, RejectedRow]] = []
    rows: list[_Row] = []
    for number, cells in raw:
        try:
            if cells["role"] not in ("sharp", "target"):
                raise ValueError(f"role {cells['role']!r} (esperado sharp ou target)")
            quote = FeedQuote(
                book=cells["book"],
                odds=_floats(cells["odds"], "odds"),
                source_ts_utc=_ts(cells["source_ts_utc"], "source_ts_utc"),
                fetched_at_utc=_required_ts(cells["fetched_at_utc"], "fetched_at_utc"),
                effective_ts_utc=_required_ts(cells["effective_ts_utc"], "effective_ts_utc"),
                flags=tuple(QualityFlag(f) for f in _split(cells["quote_flags"])),
            )
        except (ValidationError, ValueError) as exc:
            rejected.append((number, RejectedRow(f"linha {number}", _short(exc))))
            continue
        rows.append(_Row(number, cells, quote))

    groups: dict[tuple[str, str, str], list[_Row]] = {}
    for row in rows:
        key = (row.cells["match_id"], row.cells["market"], row.cells["line"])
        groups.setdefault(key, []).append(row)
    markets: dict[str, list[tuple[FeedMarket, list[_Row]]]] = {}
    for group in groups.values():
        try:
            market = _market(group)
        except (ValidationError, ValueError) as exc:
            rejected.append((group[0].line_no, RejectedRow(_lines(group), _short(exc))))
            continue
        markets.setdefault(group[0].cells["match_id"], []).append((market, group))

    matches: list[FeedMatch] = []
    for entries in markets.values():
        all_rows = [r for _, group in entries for r in group]
        try:
            matches.append(_match(entries))
        except (ValidationError, ValueError) as exc:
            rejected.append((all_rows[0].line_no, RejectedRow(_lines(all_rows), _short(exc))))
    try:
        feed = MesaFeed(
            generated_at_utc=generated,
            model_version=model_version,
            config_hash=feed_hash,
            matches=tuple(matches),
        )
    except ValidationError as exc:  # model_version/config_hash: o ficheiro inteiro é ilegível
        raise FeedFormatError(_short(exc)) from None
    return FeedImport(
        feed=feed,
        rejected=tuple(r for _, r in sorted(rejected, key=lambda item: item[0])),
        rows_read=len(raw),
    )


def _same(rows: Sequence[_Row], fields: Sequence[str], what: str) -> Mapping[str, str]:
    first = rows[0].cells
    for row in rows[1:]:
        diff = [f for f in fields if row.cells[f] != first[f]]
        if diff:
            raise ValueError(f"campos do {what} diferentes entre linhas: {diff}")
    return first


def _market(group: Sequence[_Row]) -> FeedMarket:
    cells = _same(group, _MARKET_FIELDS, "mercado")
    sharp = [r for r in group if r.cells["role"] == "sharp"]
    if len(sharp) != 1:
        raise ValueError(f"esperada 1 linha sharp por mercado, encontradas {len(sharp)}")
    line = cells["line"]
    p_model = _floats(cells["p_model"], "p_model")
    method = _DEVIG_METHODS.get(cells["devig_method"])
    if method is None:
        raise ValueError(f"devig_method desconhecido: {cells['devig_method']!r}")
    return FeedMarket(
        market=MarketKind(cells["market"]),
        line=_finite(_number(line, "line")) if line != "" else None,
        outcomes=tuple(_split(cells["outcomes"])),
        sharp=sharp[0].quote,
        targets=tuple(r.quote for r in group if r.cells["role"] == "target"),
        devig_method=method,
        p_market_fair=_floats(cells["p_market_fair"], "p_market_fair"),
        p_model=p_model or None,
        model_version=cells["market_model_version"] or None,
        p_used=_floats(cells["p_used"], "p_used"),
        p_source=ProbabilitySource(cells["p_source"]),
        flags=tuple(QualityFlag(f) for f in _split(cells["market_flags"])),
    )


def _match(entries: Sequence[tuple[FeedMarket, Sequence[_Row]]]) -> FeedMatch:
    rows = [r for _, group in entries for r in group]
    cells = _same(rows, _MATCH_FIELDS, "jogo")
    kickoff = _required_ts(cells["kickoff_utc"], "kickoff_utc")
    return FeedMatch(
        match_id=cells["match_id"],
        competition=cells["competition"],
        home=cells["home"],
        away=cells["away"],
        kickoff_utc=kickoff,
        markets=tuple(market for market, _ in entries),
    )


# --------------------------------------------------------------------------- gerador histórico


@dataclass(frozen=True, slots=True)
class GeneratorConfig:
    sharp_book: str = "pinnacle"
    target_books: tuple[str, ...] = ("bet365",)
    max_staleness: timedelta = timedelta(hours=6)
    model_version: str = MARKET_FAIR_MODEL

    def __post_init__(self) -> None:
        if self.sharp_book in self.target_books:
            raise ValueError("a casa sharp não pode ser também casa alvo")
        if len(set(self.target_books)) != len(self.target_books):
            raise ValueError(f"casas alvo repetidas: {self.target_books}")
        if self.max_staleness <= timedelta(0):
            raise ValueError("max_staleness tem de ser > 0")


@dataclass(frozen=True, slots=True)
class FeedBuild:
    feed: MesaFeed
    skipped: tuple[RejectedRow, ...]
    not_upcoming: int


def generate_feed_from_history(
    batch: HistoryBatch,
    aliases: AliasTable,
    *,
    generated_at_utc: datetime,
    config: GeneratorConfig | None = None,
) -> FeedBuild:
    """Feed que existiria em ``generated_at_utc`` (só dados com ``effective_ts <= generated_at``).

    Linhas recusadas, aliases desconhecidos e mercados sem referência vão para ``skipped``.
    """
    cfg = config or GeneratorConfig()
    generated = ensure_utc(generated_at_utc, field="generated_at_utc")
    skipped: list[RejectedRow] = [RejectedRow(r.locator, r.reason) for r in batch.rejected]

    fixtures = normalize_fixture_batch(aliases, batch.fixtures)
    skipped.extend(RejectedRow(u.locator, u.reason) for u in fixtures.unresolved)
    names = _display_names(aliases, batch.fixtures)
    upcoming = {f.match_id: f for f in fixtures.fixtures if f.kickoff_utc > generated}
    not_upcoming = len(fixtures.fixtures) - len(upcoming)

    sources = {r.fixture.source for r in batch.odds}
    odds = normalize_odds_batch(
        aliases,
        [(record, seq) for seq, record in enumerate(batch.odds, start=1)],
        dict.fromkeys(sources, 0),
    )
    skipped.extend(RejectedRow(u.locator, u.reason) for u in odds.unresolved)
    books = (cfg.sharp_book, *cfg.target_books)
    quotes = [q for q in odds.quotes if q.match_id in upcoming and q.book_id in books]
    selected = {
        r.key: r
        for r in asof_select(quotes, t_decision_utc=generated, max_staleness=cfg.max_staleness)
    }

    matches: list[FeedMatch] = []
    for match_id in sorted(upcoming):
        fixture = upcoming[match_id]
        market_keys = sorted(
            {q.market for q in quotes if q.match_id == match_id},
            key=lambda m: (m.kind.value, m.line if m.line is not None else 0.0),
        )
        markets: list[FeedMarket] = []
        for key in market_keys:
            sharp = selected.get(AsOfKey.of(match_id, key, cfg.sharp_book))
            where = f"{match_id}/{key.kind.value}{'' if key.line is None else f' {key.line}'}"
            if sharp is None or sharp.status is not AsOfStatus.SELECTED or sharp.quote is None:
                status = "sem cotação" if sharp is None else sharp.status.value
                skipped.append(RejectedRow(where, f"referência {cfg.sharp_book}: {status}"))
                continue
            targets: list[FeedQuote] = []
            for book in cfg.target_books:
                found = selected.get(AsOfKey.of(match_id, key, book))
                if (
                    found is not None
                    and found.status is AsOfStatus.SELECTED
                    and found.quote is not None
                ):
                    targets.append(_feed_quote(found.quote))
                elif found is not None:
                    skipped.append(RejectedRow(f"{where}/{book}", found.status.value))
            markets.append(_feed_market(key, sharp.quote, targets))
        if not markets:
            continue
        home, away = names[match_id]
        matches.append(
            FeedMatch(
                match_id=match_id,
                competition=fixture.competition_id,
                home=home,
                away=away,
                kickoff_utc=fixture.kickoff_utc,
                markets=tuple(markets),
            )
        )
    feed_hash = config_hash(
        {
            "generator": GENERATOR_ID,
            "sharp_book": cfg.sharp_book,
            "target_books": list(cfg.target_books),
            "max_staleness": cfg.max_staleness,
            "aliases_digest": aliases.digest,
            "devig": "power(n=2)/shin(n>=3)",
        }
    )
    feed = MesaFeed(
        generated_at_utc=generated,
        model_version=cfg.model_version,
        config_hash=feed_hash,
        matches=tuple(matches),
    )
    return FeedBuild(feed=feed, skipped=tuple(skipped), not_upcoming=not_upcoming)


def _display_names(
    aliases: AliasTable, records: Sequence[SourceFixtureRecord]
) -> dict[str, tuple[str, str]]:
    """Nomes legíveis (os da fonte) por ``match_id``; ids canónicos ficam no ``match_id``."""
    out: dict[str, tuple[str, str]] = {}
    for record in records:
        try:
            fixture = normalize_fixture(aliases, record)
        except LookupError:
            continue
        out.setdefault(fixture.match_id, (record.home_alias, record.away_alias))
    return out


def _feed_quote(quote: OddsQuote) -> FeedQuote:
    return FeedQuote(
        book=quote.book_id,
        odds=quote.odds,
        source_ts_utc=quote.source_ts_utc,
        fetched_at_utc=quote.fetched_at_utc,
        effective_ts_utc=quote.effective_ts_utc,
        flags=quote.flags,
    )


def _feed_market(key: MarketKey, sharp: OddsQuote, targets: Sequence[FeedQuote]) -> FeedMarket:
    result = devig(list(sharp.odds))
    fair = tuple(float(p) for p in result.probabilities)
    return FeedMarket(
        market=key.kind,
        line=key.line,
        outcomes=key.outcomes,
        sharp=_feed_quote(sharp),
        targets=tuple(targets),
        devig_method=result.method_used.value,
        p_market_fair=fair,
        p_used=fair,
        p_source=ProbabilitySource.MARKET_FAIR,
        flags=(QualityFlag.MODEL_MISSING, *result.flags),
    )


# --------------------------------------------------------------------------- linha de comandos


def _parse_utc(text: str) -> datetime:
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return ensure_utc(value, field="generated_at_utc")


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m evquant.presentation_alerts.feed --csv E0.csv --aliases aliases.yaml
    --generated-at 2026-05-24T14:30:00Z --json out.json --out-csv out.csv``"""
    parser = argparse.ArgumentParser(description="Gera um mesa-feed/1 a partir de CSV históricos")
    parser.add_argument("--csv", type=Path, action="append", required=True)
    parser.add_argument("--aliases", type=Path, required=True)
    parser.add_argument("--generated-at", type=_parse_utc, required=True)
    parser.add_argument("--json", type=Path, dest="json_out")
    parser.add_argument("--out-csv", type=Path)
    parser.add_argument("--target", action="append", default=None)
    args = parser.parse_args(argv)

    cfg = GeneratorConfig(target_books=tuple(args.target or ("bet365",)))
    adapter = FootballDataCsvAdapter(books=(cfg.sharp_book, *cfg.target_books))
    parts = []
    for path in args.csv:
        fetched = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        parts.append(adapter.parse_history(path.read_bytes(), fetched_at_utc=fetched))
    batch = HistoryBatch(
        fixtures=tuple(f for p in parts for f in p.fixtures),
        odds=tuple(o for p in parts for o in p.odds),
        closing=(),
        results=(),
        rejected=tuple(r for p in parts for r in p.rejected),
    )
    aliases = AliasTable.from_yaml(args.aliases.read_text(encoding="utf-8"))
    build = generate_feed_from_history(
        batch, aliases, generated_at_utc=args.generated_at, config=cfg
    )
    if args.json_out:
        args.json_out.write_text(feed_to_json(build.feed) + "\n", encoding="utf-8")
    if args.out_csv:
        args.out_csv.write_text(feed_to_csv(build.feed), encoding="utf-8")
    summary = {
        "matches": len(build.feed.matches),
        "markets": sum(len(m.markets) for m in build.feed.matches),
        "not_upcoming": build.not_upcoming,
        "skipped": len(build.skipped),
    }
    sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
