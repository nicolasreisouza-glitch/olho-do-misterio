"""Contratos ``mesa-feed/1``, ``/2`` e ``/3``: exportação/validação em JSON e CSV e gerador.

JSON
    :func:`feed_to_json` escreve JSON canónico (chaves ordenadas, timestamps UTC de largura fixa
    ``YYYY-MM-DDTHH:MM:SS.ffffffZ``); :func:`read_feed_json` valida o ficheiro inteiro (estrito:
    o produtor somos nós, qualquer erro recusa o feed).

CSV (formato próprio do evquant, uma linha por cotação)
    Cabeçalho :data:`FEED_CSV_COLUMNS` (v1), :data:`FEED_CSV_COLUMNS_V2` (v1 + modelo do jogo
    + auditoria do blend) ou :data:`FEED_CSV_COLUMNS_V3` (v2 + ``synthetic`` + ``context_json``
    do jogo + ``moves_json`` do mercado, em JSON canónico). Os campos do feed, do jogo e do
    mercado repetem-se em cada linha; listas (``outcomes``, ``odds``, probabilidades, flags)
    vão numa célula separadas por ``|``; reais com ``repr`` (ida e volta sem perdas).
    :func:`read_feed_csv` recusa por linha/mercado com relatório (:class:`FeedImport`) e só
    recusa o ficheiro inteiro se o cabeçalho ou os campos do feed forem inválidos.

Causalidade (as duas leituras): ``kickoff > generated_at`` e ``effective_ts <= generated_at``
para todas as cotações; uma violação levanta :class:`CausalityViolationError` e nunca é tratada
como "linha recusada" (um feed com look-ahead está avariado, não mal formatado).

Reprodutibilidade (v2): ``p_model_raw`` de cada mercado tem de ser exatamente (1e-9) o que
:func:`~evquant.modeling_calibration.dixon_coles.market_probabilities` dá para
``score_matrix(λ, μ, ρ, max_goals)`` do jogo; o contrato já garante ``p_model =
pool(p_model_raw, p_market_fair, weight)``. Ver :func:`model_inconsistency`.

Gerador histórico (:func:`generate_feed_from_history`)
    Reproduz o feed que existiria num instante ``generated_at_utc`` a partir dos CSV do
    Football-Data: só odds pré-fecho (o fecho nunca entra em decisões), seleção as-of por casa,
    de-vigging da referência sharp. Sem ``GeneratorConfig.model`` (v1): ``p_used =
    p_market_fair`` com ``MODEL_MISSING``. Com ``model`` (v2), por competição: Dixon-Coles
    ajustado só com resultados conhecidos em ``generated_at``, desempenho OOS walk-forward contra
    o 1X2 sharp, peso do blend e ``p_used = p_model`` (``p_source = model``). Os timestamps das
    odds são os proxies documentados do adaptador (``BACKFILL_PROXY_TS``), por isso só entram
    jogos com ``kickoff − prematch_lead <= generated_at < kickoff``. Com ``context`` (v3): contexto
    causal de cada jogo (fadiga, viagem, ausências) aplicado a (λ, μ) — também no walk-forward —,
    movimentos de linha por mercado (Steam/RLM) e Kelly sobre a distribuição Dixon-Coles nas
    linhas de quarto (``KELLY_BINARY_APPROX`` só nos jogos sem modelo).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import math
import re
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

from pydantic import ValidationError

from evquant.core_contracts.errors import FeedFormatError, ModelFitError
from evquant.core_contracts.hashing import canonical_json, config_hash
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import (
    CONTEXT_VERSION,
    MESA_FEED_VERSION,
    MESA_FEED_VERSION_2,
    MESA_FEED_VERSION_3,
    MESA_FEED_VERSIONS,
    DevigMethodName,
    FeedBlend,
    FeedMarket,
    FeedMatch,
    FeedMatchModel,
    FeedQuote,
    MarketKey,
    MarketKind,
    MarketMoves,
    MatchContext,
    MatchFixture,
    MatchResult,
    MesaFeed,
    MesaFeedVersion,
    OddsQuote,
    PlayerAvailability,
    PlayerMatchStats,
    ProbabilitySource,
    SourceFixtureRecord,
    is_quarter_line,
)
from evquant.core_contracts.timeutils import ensure_utc, from_db_text, to_db_text
from evquant.ingestion_cache.adapters.football_data_csv import FootballDataCsvAdapter
from evquant.ingestion_cache.ports import HistoryBatch, RejectedRow
from evquant.modeling_calibration.context import (
    ContextConfig,
    ScheduleCoverage,
    compute_match_context,
    lambda_multipliers,
    with_lambda_base,
)
from evquant.modeling_calibration.devig import devig
from evquant.modeling_calibration.dixon_coles import (
    MODEL_VERSION,
    DCConfig,
    DCFit,
    MatchPrediction,
    fit_dixon_coles,
    market_probabilities,
    predict_match,
    score_matrix,
)
from evquant.modeling_calibration.market_blend import (
    BLEND_VERSION,
    BlendConfig,
    OosPerformance,
    blend_probabilities,
    blend_weight,
    oos_performance,
)
from evquant.modeling_calibration.market_moves import MovesConfig, analyse_moves
from evquant.modeling_calibration.walk_forward import PastMarket, WalkForward, walk_forward_oos
from evquant.normalization_alignment.asof import AsOfKey, AsOfStatus, asof_select
from evquant.normalization_alignment.canonical_ids import (
    AliasTable,
    normalize_fixture,
    normalize_fixture_batch,
    normalize_odds_batch,
    normalize_result_batch,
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
FEED_CSV_COLUMNS_V2: Final = (
    *FEED_CSV_COLUMNS,
    "match_model_version",
    "fit_t_decision_utc",
    "lambda_home",
    "lambda_away",
    "rho",
    "max_goals",
    "match_model_flags",
    "p_model_raw",
    "blend_weight",
    "oos_skill",
    "oos_matches",
    "model_freshness",
    "market_freshness",
    "tau_factor",
)
FEED_CSV_COLUMNS_V3: Final = (*FEED_CSV_COLUMNS_V2, "synthetic", "context_json", "moves_json")
_FEED_FIELDS: Final = FEED_CSV_COLUMNS[:4]
_MATCH_FIELDS: Final = FEED_CSV_COLUMNS[4:9]
_MARKET_FIELDS: Final = FEED_CSV_COLUMNS[9:19]
_V2_ONLY: Final = FEED_CSV_COLUMNS_V2[len(FEED_CSV_COLUMNS) :]
_MATCH_MODEL_FIELDS: Final = _V2_ONLY[:7]
_BLEND_FIELDS: Final = _V2_ONLY[7:]
_V3_ONLY: Final = FEED_CSV_COLUMNS_V3[len(FEED_CSV_COLUMNS_V2) :]
_BOOLEAN: Final = {"true": True, "false": False}
MODEL_REPRODUCTION_TOLERANCE: Final = 1e-9
LIST_SEPARATOR: Final = "|"
_DEVIG_METHODS: Final[dict[str, DevigMethodName]] = {
    "shin": "shin",
    "power": "power",
    "multiplicative": "multiplicative",
}
GENERATOR_ID: Final = "football_data_history/1"
MARKET_FAIR_MODEL: Final = "market-fair/1"
BLENDED_MODEL: Final = f"{MODEL_VERSION}+{BLEND_VERSION}"
CONTEXT_MODEL: Final = f"{BLENDED_MODEL}+{CONTEXT_VERSION}"


# --------------------------------------------------------------------------- JSON


def feed_to_json(feed: MesaFeed) -> str:
    """JSON canónico do feed (determinístico byte a byte).

    Os campos opcionais (``model``/``context`` do jogo, ``blend``/``moves`` do mercado) só são
    escritos quando existem e ``synthetic`` só na v3: um ``mesa-feed/1`` ou ``/2`` sai byte a
    byte igual ao das versões anteriores (leitores antigos recusam chaves desconhecidas)."""
    data = feed.model_dump(mode="python")
    v3 = feed.schema_version == MESA_FEED_VERSION_3
    if not v3:
        del data["synthetic"]
    for match in data["matches"]:
        for key in ("model", "context"):
            if match[key] is None:
                del match[key]
        for market in match["markets"]:
            for key in ("blend", "moves"):
                if market[key] is None:
                    del market[key]
    return canonical_json(data)


def read_feed_json(text: str | bytes) -> MesaFeed:
    """Valida um feed JSON inteiro (v1, v2 ou v3, incluindo a reprodutibilidade do modelo);
    :class:`FeedFormatError` se não for válido."""
    try:
        feed = MesaFeed.model_validate_json(text)
    except ValidationError as exc:
        raise FeedFormatError(f"mesa-feed inválido: {exc}") from None
    for match in feed.matches:
        problem = model_inconsistency(match)
        if problem is not None:
            raise FeedFormatError(f"{match.match_id}: {problem}")
    return feed


def model_inconsistency(match: FeedMatch) -> str | None:
    """Motivo pelo qual o modelo do jogo não reproduz ``p_model_raw`` (``None`` se coerente)."""
    blended = [m for m in match.markets if m.blend is not None]
    if match.model is None:
        return "blend sem o modelo do jogo (model)" if blended else None
    model = match.model
    try:
        matrix = score_matrix(
            model.lambda_home, model.lambda_away, model.rho, max_goals=model.max_goals
        )
    except (ModelFitError, ValueError) as exc:
        return f"modelo não avaliável: {exc}"
    for market in match.markets:
        blend = market.blend
        if blend is None:
            continue
        expected = market_probabilities(matrix, market.key).probabilities
        worst = max(abs(a - b) for a, b in zip(expected, blend.p_model_raw, strict=True))
        if worst > MODEL_REPRODUCTION_TOLERANCE:
            line = "" if market.line is None else f" {market.line}"
            return (
                f"{market.market.value}{line}: p_model_raw não reproduz (λ, μ, ρ) "
                f"(diferença {worst:.3e})"
            )
    return None


# --------------------------------------------------------------------------- CSV


def _fmt_float(value: float | None) -> str:
    return "" if value is None else repr(float(value))


def _fmt_floats(values: Sequence[float] | None) -> str:
    return "" if values is None else LIST_SEPARATOR.join(repr(float(v)) for v in values)


def _fmt_ts(value: datetime | None) -> str:
    return "" if value is None else to_db_text(value)


def _match_model_cells(model: FeedMatchModel | None) -> list[str]:
    if model is None:
        return [""] * len(_MATCH_MODEL_FIELDS)
    return [
        model.model_version,
        _fmt_ts(model.fit_t_decision_utc),
        _fmt_float(model.lambda_home),
        _fmt_float(model.lambda_away),
        _fmt_float(model.rho),
        str(model.max_goals),
        LIST_SEPARATOR.join(f.value for f in model.flags),
    ]


def _blend_cells(blend: FeedBlend | None) -> list[str]:
    if blend is None:
        return [""] * len(_BLEND_FIELDS)
    return [
        _fmt_floats(blend.p_model_raw),
        _fmt_float(blend.weight),
        _fmt_float(blend.oos_skill),
        str(blend.oos_matches),
        _fmt_float(blend.model_freshness),
        _fmt_float(blend.market_freshness),
        _fmt_float(blend.tau_factor),
    ]


def _json_cell(value: MatchContext | MarketMoves | None) -> str:
    return "" if value is None else canonical_json(value.model_dump(mode="python"))


def feed_to_csv(feed: MesaFeed) -> str:
    """CSV ``mesa-feed/1``, ``/2`` ou ``/3``: uma linha por cotação (sharp primeiro, depois as
    alvo)."""
    v3 = feed.schema_version == MESA_FEED_VERSION_3
    v2 = v3 or feed.schema_version == MESA_FEED_VERSION_2
    out = io.StringIO()
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(FEED_CSV_COLUMNS_V3 if v3 else FEED_CSV_COLUMNS_V2 if v2 else FEED_CSV_COLUMNS)
    head = [
        feed.schema_version,
        _fmt_ts(feed.generated_at_utc),
        feed.model_version,
        feed.config_hash,
    ]
    for match in feed.matches:
        match_cells = [match.match_id, match.competition, match.home, match.away]
        match_cells.append(_fmt_ts(match.kickoff_utc))
        model_cells = _match_model_cells(match.model) if v2 else []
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
            extra = [*model_cells, *_blend_cells(market.blend)] if v2 else []
            if v3:
                extra += [
                    "true" if feed.synthetic else "false",
                    _json_cell(match.context),
                    _json_cell(market.moves),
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
                        *extra,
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
    """Lê um CSV ``mesa-feed/1``/``2``/``3`` recusando por linha/mercado/jogo (``rejected``)."""
    reader = csv.DictReader(io.StringIO(text.removeprefix("﻿"), newline=""))
    try:
        header = tuple(reader.fieldnames or ())
        missing = [c for c in FEED_CSV_COLUMNS if c not in header]
        if missing:
            raise FeedFormatError(f"CSV mesa-feed sem colunas: {missing}")
        raw = [
            (number, {k: (v or "").strip() for k, v in row.items() if k is not None})
            for number, row in enumerate(reader, start=2)
        ]
    except csv.Error as exc:  # p. ex. campo acima de csv.field_size_limit()
        raise FeedFormatError(f"CSV ilegível: {exc}") from None
    raw = [(n, r) for n, r in raw if any(r.values())]
    if not raw:
        raise FeedFormatError("CSV mesa-feed sem linhas: os campos do feed vêm em cada linha")
    head = {tuple(r[c] for c in _FEED_FIELDS) for _, r in raw}
    if len(head) != 1:
        raise FeedFormatError(f"campos do feed diferentes entre linhas: {sorted(head)}")
    ((version, generated_text, model_version, feed_hash),) = head
    if version not in MESA_FEED_VERSIONS:
        raise FeedFormatError(f"schema_version {version!r} ∉ {list(MESA_FEED_VERSIONS)}")
    v3 = version == MESA_FEED_VERSION_3
    v2 = v3 or version == MESA_FEED_VERSION_2
    if v2:
        missing_v2 = [c for c in _V2_ONLY if c not in header]
        if missing_v2:
            raise FeedFormatError(f"CSV {version} sem colunas: {missing_v2}")
    elif any(r.get(c, "") for _, r in raw for c in _V2_ONLY):
        raise FeedFormatError(f"campos de {MESA_FEED_VERSION_2} num ficheiro {MESA_FEED_VERSION}")
    synthetic = False
    if v3:
        missing_v3 = [c for c in _V3_ONLY if c not in header]
        if missing_v3:
            raise FeedFormatError(f"CSV {MESA_FEED_VERSION_3} sem colunas: {missing_v3}")
        marks = {r["synthetic"] for _, r in raw}
        if len(marks) != 1 or next(iter(marks)) not in _BOOLEAN:
            raise FeedFormatError(f"synthetic tem de ser true ou false em todas as linhas: {marks}")
        synthetic = _BOOLEAN[next(iter(marks))]
    elif any(r.get(c, "") for _, r in raw for c in _V3_ONLY):
        raise FeedFormatError(f"campos de {MESA_FEED_VERSION_3} num ficheiro {version}")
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
            market = _market(group, v2=v2, v3=v3)
        except (ValidationError, ValueError) as exc:
            rejected.append((group[0].line_no, RejectedRow(_lines(group), _short(exc))))
            continue
        markets.setdefault(group[0].cells["match_id"], []).append((market, group))

    matches: list[FeedMatch] = []
    for entries in markets.values():
        all_rows = [r for _, group in entries for r in group]
        try:
            matches.append(_match(entries, v2=v2, v3=v3))
        except (ValidationError, ValueError) as exc:
            rejected.append((all_rows[0].line_no, RejectedRow(_lines(all_rows), _short(exc))))
    try:
        feed = MesaFeed(
            schema_version=MESA_FEED_VERSION_3
            if v3
            else MESA_FEED_VERSION_2
            if v2
            else MESA_FEED_VERSION,
            synthetic=synthetic,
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


def _int(text: str, name: str) -> int:
    if not re.fullmatch(r"\d+", text):
        raise ValueError(f"{name}: inteiro inválido {text!r}")
    return int(text)


def _blend(cells: Mapping[str, str]) -> FeedBlend | None:
    values = [cells[c] for c in _BLEND_FIELDS]
    if not any(values):
        return None
    if not all(values):
        empty = [c for c in _BLEND_FIELDS if not cells[c]]
        raise ValueError(f"blend incompleto: {empty} vazios")
    return FeedBlend(
        p_model_raw=_floats(cells["p_model_raw"], "p_model_raw"),
        weight=_finite(_number(cells["blend_weight"], "blend_weight")),
        oos_skill=_finite(_number(cells["oos_skill"], "oos_skill")),
        oos_matches=_int(cells["oos_matches"], "oos_matches"),
        model_freshness=_finite(_number(cells["model_freshness"], "model_freshness")),
        market_freshness=_finite(_number(cells["market_freshness"], "market_freshness")),
        tau_factor=_finite(_number(cells["tau_factor"], "tau_factor")),
    )


def _match_model(cells: Mapping[str, str]) -> FeedMatchModel | None:
    values = [cells[c] for c in _MATCH_MODEL_FIELDS if c != "match_model_flags"]
    if not any(values) and not cells["match_model_flags"]:
        return None
    if not all(values):
        empty = [c for c in _MATCH_MODEL_FIELDS if c != "match_model_flags" and not cells[c]]
        raise ValueError(f"modelo do jogo incompleto: {empty} vazios")
    return FeedMatchModel(
        model_version=cells["match_model_version"],
        fit_t_decision_utc=_required_ts(cells["fit_t_decision_utc"], "fit_t_decision_utc"),
        lambda_home=_finite(_number(cells["lambda_home"], "lambda_home")),
        lambda_away=_finite(_number(cells["lambda_away"], "lambda_away")),
        rho=_finite(_number(cells["rho"], "rho")),
        max_goals=_int(cells["max_goals"], "max_goals"),
        flags=tuple(QualityFlag(f) for f in _split(cells["match_model_flags"])),
    )


def _market(group: Sequence[_Row], *, v2: bool, v3: bool) -> FeedMarket:
    fields = (*_MARKET_FIELDS, *(_BLEND_FIELDS if v2 else ()), *(("moves_json",) if v3 else ()))
    cells = _same(group, fields, "mercado")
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
        blend=_blend(cells) if v2 else None,
        moves=MarketMoves.model_validate_json(cells["moves_json"])
        if v3 and cells["moves_json"]
        else None,
        flags=tuple(QualityFlag(f) for f in _split(cells["market_flags"])),
    )


def _match(
    entries: Sequence[tuple[FeedMarket, Sequence[_Row]]], *, v2: bool, v3: bool
) -> FeedMatch:
    rows = [r for _, group in entries for r in group]
    fields = (
        *_MATCH_FIELDS,
        *(_MATCH_MODEL_FIELDS if v2 else ()),
        *(("context_json",) if v3 else ()),
    )
    cells = _same(rows, fields, "jogo")
    kickoff = _required_ts(cells["kickoff_utc"], "kickoff_utc")
    match = FeedMatch(
        match_id=cells["match_id"],
        competition=cells["competition"],
        home=cells["home"],
        away=cells["away"],
        kickoff_utc=kickoff,
        markets=tuple(market for market, _ in entries),
        model=_match_model(cells) if v2 else None,
        context=MatchContext.model_validate_json(cells["context_json"])
        if v3 and cells["context_json"]
        else None,
    )
    problem = model_inconsistency(match)
    if problem is not None:
        raise ValueError(problem)
    return match


# --------------------------------------------------------------------------- gerador histórico


@dataclass(frozen=True, slots=True)
class ModelSettings:
    """Modelo do feed v2: Dixon-Coles, blend e janela do desempenho OOS (``None`` = tudo)."""

    dc: DCConfig = field(default_factory=DCConfig)
    blend: BlendConfig = field(default_factory=BlendConfig)
    oos_window: timedelta | None = None

    def __post_init__(self) -> None:
        if self.oos_window is not None and self.oos_window <= timedelta(0):
            raise ValueError("oos_window tem de ser > 0")


@dataclass(frozen=True, slots=True)
class ContextSettings:
    """Contexto e movimentos de linha (``mesa-feed/3``).

    ``moves`` ``None`` = :class:`MovesConfig` com a casa sharp do gerador. ``all_competitions``
    diz se o calendário (resultados do histórico + ``ContextData.schedule``) cobre todas as
    provas das equipas; o Football-Data só traz a liga (``False``)."""

    context: ContextConfig = field(default_factory=ContextConfig)
    moves: MovesConfig | None = None
    all_competitions: bool = False
    apply_in_oos: bool = True


@dataclass(frozen=True, slots=True)
class ContextData:
    """Dados de contexto que não vêm do histórico de odds/resultados (todos opcionais)."""

    venues: Mapping[str, tuple[float, float]] | None = None
    availability: tuple[PlayerAvailability, ...] = ()
    player_stats: tuple[PlayerMatchStats, ...] = ()
    schedule: tuple[MatchResult, ...] = ()


@dataclass(frozen=True, slots=True)
class GeneratorConfig:
    sharp_book: str = "pinnacle"
    target_books: tuple[str, ...] = ("bet365",)
    max_staleness: timedelta = timedelta(hours=6)
    model_version: str = MARKET_FAIR_MODEL
    model: ModelSettings | None = None
    context: ContextSettings | None = None
    synthetic: bool = False

    def __post_init__(self) -> None:
        if self.synthetic and self.context is None:
            raise ValueError("synthetic só existe em mesa-feed/3 (exige context)")
        if self.sharp_book in self.target_books:
            raise ValueError("a casa sharp não pode ser também casa alvo")
        if len(set(self.target_books)) != len(self.target_books):
            raise ValueError(f"casas alvo repetidas: {self.target_books}")
        if self.max_staleness <= timedelta(0):
            raise ValueError("max_staleness tem de ser > 0")


@dataclass(frozen=True, slots=True)
class CompetitionModel:
    """Diagnóstico do modelo de uma competição no instante do feed."""

    competition_id: str
    fit: DCFit | None
    problems: tuple[str, ...]
    oos: OosPerformance
    walk_forward_fits: int
    walk_forward_fallbacks: int


@dataclass(frozen=True, slots=True)
class FeedBuild:
    feed: MesaFeed
    skipped: tuple[RejectedRow, ...]
    not_upcoming: int
    models: tuple[CompetitionModel, ...] = ()


def generate_feed_from_history(
    batch: HistoryBatch,
    aliases: AliasTable,
    *,
    generated_at_utc: datetime,
    config: GeneratorConfig | None = None,
    context_data: ContextData | None = None,
) -> FeedBuild:
    """Feed que existiria em ``generated_at_utc`` (só dados com ``effective_ts <= generated_at``).

    Linhas recusadas, aliases desconhecidos e mercados sem referência vão para ``skipped``. Com
    ``config.context`` o feed é ``mesa-feed/3`` (contexto + movimentos; modelo se também houver
    ``config.model``); só com ``config.model``, ``mesa-feed/2``; sem nenhum, ``mesa-feed/1``. O
    feed gerado é revalidado por inteiro (ida e volta em JSON) antes de ser devolvido.
    """
    cfg = config or GeneratorConfig()
    data = context_data or ContextData()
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
    models: dict[str, _ModelContext] = {}
    known: tuple[MatchResult, ...] = ()
    if cfg.model is not None or cfg.context is not None:
        results = normalize_result_batch(aliases, batch.results)
        skipped.extend(RejectedRow(u.locator, u.reason) for u in results.unresolved)
        known = results.results
    schedule = _schedule(known, data.schedule)
    coverage = ScheduleCoverage(
        start_utc=min((r.kickoff_utc for r in schedule), default=generated),
        all_competitions=cfg.context is not None and cfg.context.all_competitions,
    )
    adjust = (
        _context_adjust(cfg.context.context, schedule, coverage, data)
        if cfg.context is not None and cfg.context.apply_in_oos
        else None
    )
    if cfg.model is not None:
        competitions = sorted({f.competition_id for f in upcoming.values()})
        for competition in competitions:
            models[competition] = _competition_model(
                competition,
                [r for r in known if r.competition_id == competition],
                [q for q in odds.quotes if q.book_id == cfg.sharp_book],
                generated,
                cfg.model,
                adjust,
            )
    moves_config = None
    if cfg.context is not None:
        moves_config = cfg.context.moves or MovesConfig(sharp_books=(cfg.sharp_book,))
    by_match: dict[str, list[OddsQuote]] = {}
    for quote in odds.quotes:
        by_match.setdefault(quote.match_id, []).append(quote)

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
        match_model: FeedMatchModel | None = None
        match_context: MatchContext | None = None
        if cfg.context is not None:
            match_context = compute_match_context(
                fixture,
                t_decision_utc=generated,
                schedule=schedule,
                coverage=coverage,
                venues=data.venues,
                availability=data.availability,
                player_stats=data.player_stats,
                config=cfg.context.context,
            ).context
        competition_model = models.get(fixture.competition_id)
        if competition_model is not None and cfg.model is not None:
            multipliers = (1.0, 1.0) if match_context is None else lambda_multipliers(match_context)
            prediction = competition_model.predict(fixture, generated, multipliers)
            if prediction is not None:
                match_model = _feed_match_model(prediction)
                markets = [
                    _blended_market(
                        m,
                        prediction,
                        competition_model,
                        fixture,
                        generated,
                        cfg.model.blend,
                        CONTEXT_MODEL if match_context is not None else BLENDED_MODEL,
                    )
                    for m in markets
                ]
                if match_context is not None and prediction.base_lambdas is not None:
                    match_context = with_lambda_base(match_context, *prediction.base_lambdas)
                    markets = [_exact_kelly(m) for m in markets]
        if moves_config is not None:
            markets = [
                _with_moves(m, by_match.get(match_id, ()), fixture, generated, moves_config)
                for m in markets
            ]
        matches.append(
            FeedMatch(
                match_id=match_id,
                competition=fixture.competition_id,
                home=home,
                away=away,
                kickoff_utc=fixture.kickoff_utc,
                markets=tuple(markets),
                model=match_model,
                context=match_context,
            )
        )
    hashed: dict[str, object] = {
        "generator": GENERATOR_ID,
        "sharp_book": cfg.sharp_book,
        "target_books": list(cfg.target_books),
        "max_staleness": cfg.max_staleness,
        "aliases_digest": aliases.digest,
        "devig": "power(n=2)/shin(n>=3)",
    }
    if cfg.model is not None:
        hashed["model"] = {
            "version": BLENDED_MODEL,
            "dc": asdict(cfg.model.dc),
            "blend": asdict(cfg.model.blend),
            "oos_window": cfg.model.oos_window,
        }
    version: MesaFeedVersion = MESA_FEED_VERSION if cfg.model is None else MESA_FEED_VERSION_2
    model_version = cfg.model_version if cfg.model is None else BLENDED_MODEL
    if cfg.context is not None and moves_config is not None:
        version = MESA_FEED_VERSION_3
        model_version = cfg.model_version if cfg.model is None else CONTEXT_MODEL
        hashed["context"] = {
            "version": CONTEXT_VERSION,
            "config": asdict(cfg.context.context),
            "moves": asdict(moves_config),
            "all_competitions": cfg.context.all_competitions,
            "apply_in_oos": cfg.context.apply_in_oos,
            "venues": None
            if data.venues is None
            else {k: list(v) for k, v in sorted(data.venues.items())},
            "synthetic": cfg.synthetic,
        }
    feed = MesaFeed(
        schema_version=version,
        synthetic=cfg.synthetic,
        generated_at_utc=generated,
        model_version=model_version,
        config_hash=config_hash(hashed),
        matches=tuple(matches),
    )
    # Fail-closed: model_copy() não revalida; a ida e volta em JSON valida o feed inteiro.
    feed = read_feed_json(feed_to_json(feed))
    return FeedBuild(
        feed=feed,
        skipped=tuple(skipped),
        not_upcoming=not_upcoming,
        models=tuple(c.report for c in models.values()),
    )


@dataclass(frozen=True, slots=True)
class _ModelContext:
    report: CompetitionModel

    def predict(
        self,
        fixture: MatchFixture,
        generated: datetime,
        multipliers: tuple[float, float] = (1.0, 1.0),
    ) -> MatchPrediction | None:
        fit = self.report.fit
        if fit is None:
            return None
        return predict_match(
            fit,
            fixture.home_team_id,
            fixture.away_team_id,
            kickoff_utc=fixture.kickoff_utc,
            t_decision_utc=generated,
            lambda_multipliers=multipliers,
        )


def _schedule(*groups: Sequence[MatchResult]) -> tuple[MatchResult, ...]:
    """Calendário único por ``match_id`` (fica o resultado conhecido mais cedo)."""
    out: dict[str, MatchResult] = {}
    for group in groups:
        for result in group:
            previous = out.get(result.match_id)
            if previous is None or result.effective_ts_utc < previous.effective_ts_utc:
                out[result.match_id] = result
    return tuple(out[k] for k in sorted(out))


def _context_adjust(
    config: ContextConfig,
    schedule: Sequence[MatchResult],
    coverage: ScheduleCoverage,
    data: ContextData,
) -> Callable[[MatchResult, datetime], tuple[float, float]]:
    """Multiplicadores do contexto de um jogo passado no instante da sua previsão OOS."""

    def adjust(result: MatchResult, at: datetime) -> tuple[float, float]:
        fixture = MatchFixture(
            match_id=result.match_id,
            competition_id=result.competition_id,
            home_team_id=result.home_team_id,
            away_team_id=result.away_team_id,
            kickoff_utc=result.kickoff_utc,
        )
        report = compute_match_context(
            fixture,
            t_decision_utc=at,
            schedule=schedule,
            coverage=coverage,
            venues=data.venues,
            availability=data.availability,
            player_stats=data.player_stats,
            config=config,
        )
        return lambda_multipliers(report.context)

    return adjust


def _exact_kelly(market: FeedMarket) -> FeedMarket:
    """Com modelo (v3), a linha de quarto usa o Kelly E[log] da distribuição: sem a flag."""
    if QualityFlag.KELLY_BINARY_APPROX not in market.flags:
        return market
    flags = tuple(f for f in market.flags if f is not QualityFlag.KELLY_BINARY_APPROX)
    return market.model_copy(update={"flags": flags})


def _with_moves(
    market: FeedMarket,
    quotes: Sequence[OddsQuote],
    fixture: MatchFixture,
    generated: datetime,
    config: MovesConfig,
) -> FeedMarket:
    moves = analyse_moves(
        quotes,
        match_id=fixture.match_id,
        market=market.key,
        kickoff_utc=fixture.kickoff_utc,
        t_decision_utc=generated,
        config=config,
    )
    return market.model_copy(update={"moves": moves})


def _past_markets(results: Sequence[MatchResult], quotes: Sequence[OddsQuote]) -> list[PastMarket]:
    """1X2 justo da última cotação sharp antes do kickoff de cada jogo com resultado."""
    wanted = {r.match_id for r in results}
    latest: dict[str, OddsQuote] = {}
    for quote in quotes:
        if quote.match_id not in wanted or quote.market.kind is not MarketKind.ONE_X_TWO:
            continue
        if quote.effective_ts_utc >= quote.kickoff_utc:
            continue
        best = latest.get(quote.match_id)
        if best is None or (quote.effective_ts_utc, quote.ingestion_seq_id) > (
            best.effective_ts_utc,
            best.ingestion_seq_id,
        ):
            latest[quote.match_id] = quote
    out: list[PastMarket] = []
    for match_id in sorted(latest):
        quote = latest[match_id]
        probs = tuple(float(p) for p in devig(list(quote.odds)).probabilities)
        out.append(
            PastMarket(
                match_id=match_id,
                kickoff_utc=quote.kickoff_utc,
                effective_ts_utc=quote.effective_ts_utc,
                p_market_fair=(probs[0], probs[1], probs[2]),
            )
        )
    return out


def _competition_model(
    competition: str,
    results: Sequence[MatchResult],
    sharp_quotes: Sequence[OddsQuote],
    generated: datetime,
    settings: ModelSettings,
    adjust: Callable[[MatchResult, datetime], tuple[float, float]] | None = None,
) -> _ModelContext:
    """Walk-forward OOS + ajuste final em ``generated`` (com o último ajuste como fallback)."""
    walk = WalkForward((), 0, 0, 0, None)
    if results:
        walk = walk_forward_oos(
            results,
            _past_markets(results, sharp_quotes),
            t_decision_utc=generated,
            config=settings.dc,
            adjust=adjust,
        )
    oos = oos_performance(walk.observations, t_decision_utc=generated, window=settings.oos_window)
    fit: DCFit | None = None
    problems: tuple[str, ...] = ()
    try:
        report = fit_dixon_coles(
            results, t_decision_utc=generated, config=settings.dc, previous=walk.last_fit
        )
        fit, problems = report.fit, report.problems
    except ModelFitError as exc:
        problems = (str(exc),)
    return _ModelContext(
        CompetitionModel(
            competition_id=competition,
            fit=fit,
            problems=problems,
            oos=oos,
            walk_forward_fits=walk.fits,
            walk_forward_fallbacks=walk.fallbacks,
        )
    )


def _feed_match_model(prediction: MatchPrediction) -> FeedMatchModel:
    # Sem fonte de xG no histórico do Football-Data: o modelo corre só com golos (explícito).
    return FeedMatchModel(
        model_version=prediction.model_version,
        fit_t_decision_utc=prediction.fit_t_decision_utc,
        lambda_home=prediction.matrix.lambda_home,
        lambda_away=prediction.matrix.lambda_away,
        rho=prediction.matrix.rho,
        max_goals=prediction.matrix.max_goals,
        flags=(*prediction.flags, QualityFlag.XG_MISSING),
    )


def _blended_market(
    market: FeedMarket,
    prediction: MatchPrediction,
    context: _ModelContext,
    fixture: MatchFixture,
    generated: datetime,
    blend_config: BlendConfig,
    model_version: str = BLENDED_MODEL,
) -> FeedMarket:
    fit = context.report.fit
    if fit is None:
        return market
    raw = market_probabilities(prediction.matrix, market.key).probabilities
    weight = blend_weight(
        kickoff_utc=fixture.kickoff_utc,
        t_decision_utc=generated,
        model_info_ts_utc=fit.max_input_effective_ts_utc or fit.t_decision_utc,
        market_effective_ts_utc=market.sharp.effective_ts_utc,
        oos=context.report.oos,
        model_flags=prediction.flags,
        config=blend_config,
    )
    result = blend_probabilities(raw, market.p_market_fair, weight)
    flags: list[QualityFlag] = [f for f in market.flags if f is not QualityFlag.MODEL_MISSING]
    flags.extend(result.flags)
    return market.model_copy(
        update={
            "p_model": result.p_model,
            "model_version": model_version,
            "p_used": result.p_model,
            "p_source": ProbabilitySource.MODEL,
            "blend": FeedBlend(
                p_model_raw=raw,
                weight=weight.weight,
                oos_skill=weight.oos_skill,
                oos_matches=weight.oos_matches,
                model_freshness=weight.model_freshness,
                market_freshness=weight.market_freshness,
                tau_factor=weight.tau_factor,
            ),
            "flags": tuple(sorted(set(flags), key=lambda f: f.value)),
        }
    )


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
        flags=(QualityFlag.MODEL_MISSING, *result.flags, *_kelly_flags(key)),
    )


def _kelly_flags(key: MarketKey) -> tuple[QualityFlag, ...]:
    """Linhas x.25/x.75: o Kelly binário com ``p`` sem push é só aproximado."""
    return (QualityFlag.KELLY_BINARY_APPROX,) if is_quarter_line(key.line) else ()


# --------------------------------------------------------------------------- linha de comandos


def _parse_utc(text: str) -> datetime:
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    return ensure_utc(value, field="generated_at_utc")


def _read_venues(path: Path) -> dict[str, tuple[float, float]]:
    """``{"team_id": [lat, lon]}``; qualquer outra forma é recusada (nada é adivinhado)."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise FeedFormatError("venues: esperado um objeto JSON {team_id: [lat, lon]}")
    out: dict[str, tuple[float, float]] = {}
    for team, coords in raw.items():
        if (
            not isinstance(coords, list)
            or len(coords) != 2
            or not all(isinstance(c, int | float) and not isinstance(c, bool) for c in coords)
        ):
            raise FeedFormatError(f"venues[{team!r}]: esperado [lat, lon]")
        out[str(team)] = (float(coords[0]), float(coords[1]))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m evquant.presentation_alerts.feed --csv E0_2425.csv --csv E0.csv --aliases
    aliases.yaml --generated-at 2026-05-24T14:30:00Z --model --context --json out.json``

    Sem ``--model`` gera ``mesa-feed/1`` (só mercado); com ``--model``, ``mesa-feed/2``; com
    ``--context`` (e opcionalmente ``--venues`` = JSON ``{"team_id": [lat, lon]}``),
    ``mesa-feed/3``."""
    parser = argparse.ArgumentParser(description="Gera um mesa-feed a partir de CSV históricos")
    parser.add_argument("--csv", type=Path, action="append", required=True)
    parser.add_argument("--aliases", type=Path, required=True)
    parser.add_argument("--generated-at", type=_parse_utc, required=True)
    parser.add_argument("--json", type=Path, dest="json_out")
    parser.add_argument("--out-csv", type=Path)
    parser.add_argument("--target", action="append", default=None)
    parser.add_argument("--model", action="store_true", help="Dixon-Coles + blend (mesa-feed/2)")
    parser.add_argument(
        "--context", action="store_true", help="contexto + movimentos de linha (mesa-feed/3)"
    )
    parser.add_argument("--venues", type=Path, help="JSON {team_id: [lat, lon]} (com --context)")
    args = parser.parse_args(argv)
    if args.venues is not None and not args.context:
        parser.error("--venues exige --context")

    cfg = GeneratorConfig(
        target_books=tuple(args.target or ("bet365",)),
        model=ModelSettings() if args.model else None,
        context=ContextSettings() if args.context else None,
    )
    data = ContextData(
        venues=None if args.venues is None else _read_venues(args.venues),
    )
    adapter = FootballDataCsvAdapter(books=(cfg.sharp_book, *cfg.target_books))
    parts = []
    for path in args.csv:
        fetched = datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)
        parts.append(adapter.parse_history(path.read_bytes(), fetched_at_utc=fetched))
    batch = HistoryBatch(
        fixtures=tuple(f for p in parts for f in p.fixtures),
        odds=tuple(o for p in parts for o in p.odds),
        closing=(),
        results=tuple(r for p in parts for r in p.results) if args.model or args.context else (),
        rejected=tuple(r for p in parts for r in p.rejected),
    )
    aliases = AliasTable.from_yaml(args.aliases.read_text(encoding="utf-8"))
    build = generate_feed_from_history(
        batch, aliases, generated_at_utc=args.generated_at, config=cfg, context_data=data
    )
    if args.json_out:
        args.json_out.write_text(feed_to_json(build.feed) + "\n", encoding="utf-8")
    if args.out_csv:
        args.out_csv.write_text(feed_to_csv(build.feed), encoding="utf-8")
    summary: dict[str, object] = {
        "schema_version": build.feed.schema_version,
        "matches": len(build.feed.matches),
        "markets": sum(len(m.markets) for m in build.feed.matches),
        "not_upcoming": build.not_upcoming,
        "skipped": len(build.skipped),
    }
    for model in build.models:
        summary[model.competition_id] = {
            "status": None if model.fit is None else model.fit.status.value,
            "problems": list(model.problems),
            "oos_matches": model.oos.n,
            "oos_model_log_loss": model.oos.model_log_loss,
            "oos_market_log_loss": model.oos.market_log_loss,
            "walk_forward_fits": model.walk_forward_fits,
            "walk_forward_fallbacks": model.walk_forward_fallbacks,
        }
    sys.stdout.write(json.dumps(summary, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
