"""Gera fixtures do núcleo Python para validar a porta JS (app/quant.js).

Uso: ``PYTHONPATH=src python3 app/make_fixtures.py <saída.json>`` e depois
``node app/quant.test.mjs <saída.json>``. Cada caso traz o veredicto do Python (valor exato,
erro ou localizadores de recusa); o teste JS exige o mesmo resultado.
"""

from __future__ import annotations

import copy
import csv
import io
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Final

import numpy as np
from pydantic import TypeAdapter, ValidationError

from evquant.core_contracts.errors import (
    CausalityViolationError,
    DevigNumericalError,
    FeedFormatError,
    InvalidPortfolioError,
    InvalidRiskConfigError,
    ModelFitError,
)
from evquant.core_contracts.numeric import logarithmic_pool
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import (
    FeedMarket,
    FeedMatch,
    MarketKey,
    MarketKind,
    is_quarter_line,
)
from evquant.core_contracts.timeutils import UtcDatetime, epoch_microseconds, from_db_text
from evquant.modeling_calibration.devig import DevigMethod, devig
from evquant.modeling_calibration.dixon_coles import (
    DEFAULT_TAIL_TOLERANCE,
    feasible_rho,
    grid_size,
    market_probabilities,
    score_matrix,
)
from evquant.presentation_alerts.feed import (
    FEED_CSV_COLUMNS,
    FEED_CSV_COLUMNS_V2,
    FEED_CSV_COLUMNS_V3,
    model_inconsistency,
    read_feed_csv,
    read_feed_json,
)
from evquant.presentation_alerts.opportunities import Preferences, auto_multiples, recommend
from evquant.risk_bankroll.clv import closing_line_value
from evquant.risk_bankroll.kelly import BetCandidate, KellyConfig, size_stakes
from evquant.risk_bankroll.multiples import (
    Leg,
    MultipleConfig,
    Position,
    multiple_of,
    multiple_problem,
    project_positions,
    settle_multiple,
    size_multiple,
)
from evquant.risk_bankroll.quarter_kelly import (
    SettlementDistribution,
    kelly_distribution,
    log_growth_slope,
    selection_distribution,
    size_new_bet_distribution,
    tilt_distribution,
)
from evquant.risk_bankroll.sequential import (
    OpenPosition,
    final_stake,
    min_value_odds,
    size_new_bet,
)
from evquant.risk_bankroll.settlement import BetResult, calibration_counts, settle_pnl

EXAMPLES = Path(__file__).resolve().parent / "examples"
Json = dict[str, Any]


def devig_and_kelly(rng: np.random.Generator) -> tuple[list[Json], list[Json]]:
    markets: list[list[float]] = [
        [2.10, 3.40, 3.60], [1.90, 1.95], [2.0, 4.0, 4.0], [2.10, 3.90, 4.20],
        [2.05, 2.10], [2.0, 2.0], [1.001, 500.0], [1.0000001, 1e300], [1.5, 1.5],
    ]  # fmt: skip
    for n in (2, 3, 3, 3, 4):
        for _ in range(60):
            p = rng.dirichlet(np.full(n, 2.0))
            p = np.clip(p, 0.01, None)
            p /= p.sum()
            implied = p * (1.0 + rng.uniform(-0.03, 0.12))
            if implied.max() < 0.97:
                markets.append((1.0 / implied).round(3).tolist())
    devig_cases: list[Json] = []
    for odds in markets:
        for method in (DevigMethod.SHIN, DevigMethod.POWER, DevigMethod.MULTIPLICATIVE):
            try:
                r = devig(odds, method)
                devig_cases.append({
                    "odds": odds, "method": method.value, "p": r.probabilities.tolist(),
                    "used": r.method_used.value, "param": r.parameter,
                    "flags": sorted(f.value for f in r.flags), "error": None,
                })  # fmt: skip
            except DevigNumericalError:
                devig_cases.append({"odds": odds, "method": method.value, "error": "degenerate"})
    kelly_cases: list[Json] = []
    cfg = KellyConfig()
    for _ in range(400):
        pk = float(rng.uniform(0.05, 0.9))
        o = float(1.02 + rng.exponential(1.5))
        (d,) = size_stakes([BetCandidate("a", "E", "R", pk, o)], cfg)
        kelly_cases.append({
            "p": pk, "o": o, "ev": d.expected_value, "kf": d.kelly_full,
            "stake": d.stake_pct, "adj": [a.value for a in d.adjustments],
        })  # fmt: skip
    return devig_cases, kelly_cases


def _config(rng: np.random.Generator) -> KellyConfig:
    if rng.uniform() < 0.3:
        return KellyConfig()
    stake = float(rng.uniform(0.005, 0.05))
    event = stake + float(rng.uniform(0.0, 0.05))
    round_ = min(1.0, event + float(rng.uniform(0.0, 0.2)))
    return KellyConfig(
        alpha=float(rng.uniform(0.05, 1.0)),
        max_stake_pct=stake,
        max_event_pct=event,
        max_round_pct=round_,
        rho_event=float(rng.uniform(0.0, 1.0)),
        rho_round=float(rng.uniform(0.0, 0.3)),
        rho_direction=float(rng.uniform(0.0, 1.0)),
    )


def sequential(rng: np.random.Generator) -> list[Json]:
    """Apostas abertas aleatórias: o JS tem de reproduzir cada campo bit a bit."""
    events, rounds, dirs = ["E1", "E2", "E3", "E4"], ["R1", "R2"], [None, "OVER", "UNDER"]
    cases: list[Json] = []
    for _ in range(600):
        cfg = _config(rng)
        open_positions = [
            OpenPosition(
                event_id=str(rng.choice(events)),
                round_id=str(rng.choice(rounds)),
                stake_pct=0.0 if rng.uniform() < 0.1 else float(rng.uniform(0.0, 0.03)),
                direction_key=dirs[int(rng.integers(3))],
            )
            for _ in range(int(rng.integers(0, 9)))
        ]
        cand = BetCandidate(
            "novo",
            str(rng.choice(events)),
            str(rng.choice(rounds)),
            float(rng.uniform(0.02, 0.95)),
            float(1.01 + rng.exponential(1.5)),
            dirs[int(rng.integers(3))],
        )
        d = size_new_bet(cand, open_positions, cfg)
        min_ev = float(rng.choice([0.0, 0.02, 0.05, float(rng.uniform(0.0, 0.2))]))
        cases.append({
            "cfg": {
                "alpha": cfg.alpha, "max_stake_pct": cfg.max_stake_pct,
                "max_event_pct": cfg.max_event_pct, "max_round_pct": cfg.max_round_pct,
                "rho_event": cfg.rho_event, "rho_round": cfg.rho_round,
                "rho_direction": cfg.rho_direction,
            },
            "cand": {
                "p": cand.p_model, "odds": cand.odds_exec, "event_id": cand.event_id,
                "round": cand.round_id, "direction": cand.direction_key or "",
            },
            "open": [
                {"event_id": o.event_id, "round": o.round_id,
                 "direction": o.direction_key or "", "stake_pct": o.stake_pct}
                for o in open_positions
            ],
            "out": {
                "ev": d.expected_value, "kellyFull": d.kelly_full,
                "kellyFrac": d.kelly_fractional, "corr": d.correlation_factor,
                "stakePct": d.stake_pct, "usedEvent": d.used_event_pct,
                "usedRound": d.used_round_pct, "adjustments": [a.value for a in d.adjustments],
            },
            "min_ev": min_ev,
            "final": final_stake(d, min_ev),
            "min_odds": min_value_odds(cand.p_model, min_ev),
        })  # fmt: skip
    return cases


def settlement_and_clv(rng: np.random.Generator) -> tuple[list[Json], list[Json], list[Json]]:
    settle: list[Json] = []
    for _ in range(300):
        stake = float(rng.uniform(0.0, 100.0))
        odds = float(1.01 + rng.exponential(1.5))
        settle.extend(
            {"stake": stake, "odds": odds, "res": r.value, "pnl": settle_pnl(stake, odds, r)}
            for r in BetResult
        )
    clv = []
    for _ in range(300):
        n = int(rng.choice([2, 3]))
        p = rng.dirichlet(np.full(n, 2.0))
        p = np.clip(p, 0.03, None)
        p /= p.sum()
        closing = (1.0 / (p * (1.0 + rng.uniform(0.01, 0.08)))).round(3).tolist()
        if min(closing) <= 1.01:
            continue
        method = DevigMethod(str(rng.choice(["shin", "power", "multiplicative"])))
        sel = int(rng.integers(n))
        o = float(closing[sel] * rng.uniform(0.9, 1.15))
        o = max(o, 1.01)
        r = closing_line_value(o, closing, sel, method)
        case: Json = {"o": o, "closing": closing, "sel": sel, "method": method.value}
        case.update(clvOdds=r.clv_odds, clvNoVig=r.clv_no_vig, pClose=r.p_close)
        clv.append(case)
    counts = []
    values = [r.value for r in BetResult]
    for _ in range(50):
        results = [values[int(i)] for i in rng.integers(0, len(values), int(rng.integers(0, 30)))]
        c = calibration_counts([BetResult(v) for v in results])
        counts.append({"results": results, "binary": c.binary, "void": c.void, "half": c.half})
    return settle, clv, counts


# --------------------------------------------------------------------------- tempo

ISO_TEXTS = [
    "2026-01-07T19:30:00Z", "2026-01-07 19:30:00Z", "2026-01-07t19:30:00z", "2026-01-07T19:30Z",
    "2026-01-07T19:30:00.1234567Z", "2026-01-07T19:30:00.123Z", "2026-01-07T19:30:00,5Z",
    "2026-01-07T19:30:00+0000", "2026-01-07T19:30:00+01:00", "2026-01-07T19:30:00-02:30",
    "2026-01-07T19:30:00+23:59", "2026-01-07T19:30:00+24:00", "2026-01-07T19:30:00+05:60",
    "2026-01-07T19:30:00", "2026-01-07", "2026-02-30T19:30:00Z", "2026-02-29T00:00:00Z",
    "2028-02-29T00:00:00Z", "2026-01-07T24:00:00Z", "2026-01-07T19:60:00Z",
    "2026-01-07T19:30:60Z", "+2026-01-07T19:30:00Z", "1767814200", "2026-01-07T19:30:00+01",
    "2026-01-07T19:30:00.Z", "2026-13-01T00:00:00Z", "0001-01-01T00:00:00Z",
    "1969-12-31T23:59:59.999999Z", "2026-01-07T19:30:00.000000Z", " 2026-01-07T19:30:00Z",
    "2026-01-07T19:30:00Z ", "2026-1-07T19:30:00Z", "2026-01-07T19:30:00ZZ",
]  # fmt: skip
STRICT_TEXTS = [
    "2026-01-07T19:30:00.000000Z", "2026-01-07T19:30:00.123456Z", "2026-01-07T19:30:00Z",
    "2026-01-07 19:30:00.000000Z", "2026-01-07T19:30:00.000000+00:00",
    "2026-01- 7T19:30:00.000000Z",
    "2026-02-30T19:30:00.000000Z", "2026-01-07T19:30:00.0000000Z", "2026-01-07t19:30:00.000000Z",
    "2026-01-07T19:30:00.000000z", "2026-01-07T24:00:00.000000Z",
]  # fmt: skip


def timestamps() -> tuple[list[Json], list[Json]]:
    adapter = TypeAdapter(UtcDatetime)
    iso = []
    for text in ISO_TEXTS:
        try:
            value = adapter.validate_json(json.dumps(text))
            iso.append({"text": text, "us": epoch_microseconds(value)})
        except ValidationError:
            iso.append({"text": text, "us": None})
    strict = []
    for text in STRICT_TEXTS:
        try:
            strict.append({"text": text, "us": epoch_microseconds(from_db_text(text))})
        except ValueError:
            strict.append({"text": text, "us": None})
    return iso, strict


# --------------------------------------------------------------------------- feed: JSON

Mutation = Callable[[Json], None]


def _set(path: str, value: Any) -> Mutation:
    def apply(obj: Json) -> None:
        *head, last = path.split(".")
        target: Any = obj
        for key in head:
            target = target[int(key)] if isinstance(target, list) else target[key]
        if isinstance(target, list):
            target[int(last)] = value
        else:
            target[last] = value

    return apply


def _drop(path: str) -> Mutation:
    def apply(obj: Json) -> None:
        *head, last = path.split(".")
        target: Any = obj
        for key in head:
            target = target[int(key)] if isinstance(target, list) else target[key]
        del target[last]

    return apply


def _both(*mutations: Mutation) -> Mutation:
    def apply(obj: Json) -> None:
        for m in mutations:
            m(obj)

    return apply


def _skewed(obj: Json) -> None:
    sharp = obj["sharp"]
    sharp["flags"] = ["clock_skew"]
    sharp["fetched_at_utc"] = "2026-01-07T18:30:00.000000Z"
    sharp["source_ts_utc"] = "2026-01-07T18:31:00.000000Z"
    sharp["effective_ts_utc"] = "2026-01-07T18:31:00.000000Z"


def _model(obj: Json) -> None:
    obj["p_model"] = list(obj["p_market_fair"])
    obj["model_version"] = "poisson/1"
    obj["p_source"] = "model"
    obj["flags"] = []


def _join_outcomes(obj: Json) -> None:
    obj["outcomes"] = ["|".join(obj["outcomes"][:2]), *obj["outcomes"][2:]]


def _shift_fair(delta: float) -> Mutation:
    def apply(obj: Json) -> None:
        obj["p_market_fair"][0] += delta
        obj["p_used"][0] = obj["p_market_fair"][0]

    return apply


def _ulp_used(obj: Json) -> None:
    obj["p_used"][0] = float(np.nextafter(obj["p_used"][0], 1.0))


def _dup_target(obj: Json) -> None:
    obj["targets"] = [obj["targets"][0], {**obj["targets"][0], "book": " bet365 "}]


def market_mutations(kind: str) -> dict[str, Mutation]:
    """Mutações de um mercado válido (cada uma com o veredicto do FeedMarket)."""
    first = 1 if kind == "1X2" else 0
    m: dict[str, Mutation] = {
        "base": lambda o: None,
        "extra key": _set("nota", "x"),
        "extra key sharp": _set("sharp.nota", "x"),
        "odds texto": _set("sharp.odds.0", "2.5"),
        "odds booleano": _set("sharp.odds.0", True),
        "odds inteiro": _set("sharp.odds.0", 2),
        "odds = 1": _set("sharp.odds.0", 1.0),
        "odds vazias": _set("sharp.odds", []),
        "target com odds a menos": _set("targets.0.odds", [2.0]),
        "targets null": _set("targets", None),
        "targets ausente": _drop("targets"),
        "targets vazio": _set("targets", []),
        "casas alvo repetidas (trim)": _dup_target,
        "book em branco": _set("targets.0.book", "  "),
        "book numérico": _set("targets.0.book", 365),
        "flags null": _set("flags", None),
        "flag desconhecida": _set("sharp.flags", ["backfill_proxy_ts", "inventada"]),
        "flags repetidas": _set("flags", ["model_missing", "model_missing"]),
        "flags ausentes (model_missing obrigatória)": _drop("flags"),
        "linha texto": _set("line", "2.5"),
        "linha booleana": _set("line", True),
        "linha 2.3": _set("line", 2.3),
        "linha quase 2.5 (dentro da tolerância)": _set("line", 2.5 + 1e-10),
        "linha 2.5+1e-8": _set("line", 2.5 + 1e-8),
        "linha 0": _set("line", 0.0),
        "linha -0.0": _set("line", -0.0),
        "linha null": _set("line", None),
        "linha ausente": _drop("line"),
        "linha -1.75": _set("line", -1.75),
        "outcomes trocados": lambda o: o["outcomes"].reverse(),
        "outcomes juntos por |": _join_outcomes,
        "outcomes ausentes": _drop("outcomes"),
        "mercado toString": _set("market", "toString"),
        "mercado minúsculas": _set("market", kind.lower()),
        "devig Shin": _set("devig_method", "Shin"),
        "p 0": _set(f"p_market_fair.{first}", 0.0),
        "p texto": _set("p_used.0", "0.5"),
        "soma fora por 2e-9": _shift_fair(2e-9),
        "soma fora por 5e-10": _shift_fair(5e-10),
        "p_used difere 1 ulp": _ulp_used,
        "p_model válido": _model,
        "p_model sem model_version": _both(_model, _drop("model_version")),
        "p_model com model_missing": _both(_model, _set("flags", ["model_missing"])),
        "p_model com model_version vazio": _both(_model, _set("model_version", " ")),
        "p_source model sem p_model": _set("p_source", "model"),
        "model_version sem p_model": _set("model_version", "poisson/1"),
        "p_model e p_used de market_fair": _both(_model, _set("p_source", "market_fair")),
        "source_ts vazio": _set("sharp.source_ts_utc", ""),
        "source_ts null": _set("sharp.source_ts_utc", None),
        "fetched naive": _set("sharp.fetched_at_utc", "2026-01-07T18:30:00"),
        "fetched número": _set("sharp.fetched_at_utc", 1767810600),
        "clock skew coerente": _skewed,
        "clock skew sem flag": _both(_skewed, _set("sharp.flags", [])),
        "efetivo errado sem backfill": _both(
            _skewed, _set("sharp.effective_ts_utc", "2026-01-07T18:30:00Z")
        ),
        "efetivo com outra escrita do mesmo instante": _both(
            _skewed, _set("sharp.effective_ts_utc", "2026-01-07T19:31:00+01:00")
        ),
        "efetivo com fração truncada": _both(
            _skewed,
            _set("sharp.source_ts_utc", "2026-01-07T18:31:00.1234567Z"),
            _set("sharp.effective_ts_utc", "2026-01-07T18:31:00.123456Z"),
        ),
        "backfill com efetivo arbitrário": _set("sharp.effective_ts_utc", "2020-01-01T00:00:00Z"),
        "fuso +24:00": _set("sharp.fetched_at_utc", "2026-01-07T18:30:00+24:00"),
        "sharp null": _set("sharp", None),
        "sharp ausente": _drop("sharp"),
    }  # fmt: skip
    return m


def _verdict(model: type[FeedMarket] | type[FeedMatch], obj: Json) -> Json:
    try:
        v = model.model_validate_json(json.dumps(obj))
    except ValidationError as exc:
        return {"ok": False, "why": "; ".join(str(e["msg"]) for e in exc.errors())[:200]}
    if isinstance(v, FeedMarket):
        return {
            "ok": True, "line": v.line, "flags": [f.value for f in v.flags],
            "sharp_flags": [f.value for f in v.sharp.flags], "books": [t.book for t in v.targets],
            "p_used": list(v.p_used),
        }  # fmt: skip
    assert isinstance(v, FeedMatch)
    problem = model_inconsistency(v)  # o leitor do feed exige-a; o JS valida-a no jogo
    if problem is not None:
        return {"ok": False, "why": problem}
    return {"ok": True, "home": v.home, "away": v.away, "markets": len(v.markets)}


def feed_json_cases() -> tuple[list[Json], list[Json], list[Json]]:
    feed = json.loads((EXAMPLES / "mesa-feed-v1-exemplo.json").read_text("utf-8"))
    markets = []
    for base in feed["matches"][0]["markets"]:
        for name, mutate in market_mutations(base["market"]).items():
            obj = copy.deepcopy(base)
            mutate(obj)
            markets.append({"name": f"{base['market']}: {name}", "obj": obj,
                            "py": _verdict(FeedMarket, obj)})  # fmt: skip
    match_mutations: dict[str, Mutation] = {
        "base": lambda o: None,
        "casa = fora": _set("away", "Bournemouth"),
        "casa = fora após trim": _both(_set("home", " X"), _set("away", "X ")),
        "match_id vazio": _set("match_id", " "),
        "kickoff naive": _set("kickoff_utc", "2026-01-07T19:30:00"),
        "kickoff número": _set("kickoff_utc", 1767814200),
        "kickoff com fuso": _set("kickoff_utc", "2026-01-07T20:30:00+01:00"),
        "mercados repetidos": lambda o: o["markets"].append(copy.deepcopy(o["markets"][0])),
        "sem mercados": _set("markets", []),
        "campo extra": _set("odds", 1),
        "competition ausente": _drop("competition"),
    }
    matches = []
    for name, mutate in match_mutations.items():
        obj = copy.deepcopy(feed["matches"][0])
        mutate(obj)
        matches.append({"name": name, "obj": obj, "py": _verdict(FeedMatch, obj)})
    file_mutations: dict[str, Mutation] = {
        "base": lambda o: None,
        "schema_version ausente (default)": _drop("schema_version"),
        "schema_version 2": _set("schema_version", "mesa-feed/2"),
        "generated naive": _set("generated_at_utc", "2026-01-07T19:00:00"),
        "generated número": _set("generated_at_utc", 1767812400),
        "config_hash inválido": _set("config_hash", "sha256:abc"),
        "model_version vazio": _set("model_version", ""),
        "campo extra": _set("extra", True),
        "matches ausente": _drop("matches"),
        "look-ahead (gerado antes do efetivo)": _set("generated_at_utc", "2026-01-07T18:00:00Z"),
        "kickoff antes de generated": _set("generated_at_utc", "2026-01-07T19:45:00Z"),
        "generated com fuso": _set("generated_at_utc", "2026-01-07T20:00:00+01:00"),
    }
    files = []
    for name, mutate in file_mutations.items():
        obj = copy.deepcopy(feed)
        mutate(obj)
        text = json.dumps(obj)
        try:
            parsed = read_feed_json(text)
            py: Json = {"fatal": False, "matches": len(parsed.matches)}
        except (FeedFormatError, CausalityViolationError) as exc:
            py = {"fatal": True, "kind": type(exc).__name__}
        files.append({"name": name, "text": text, "py": py})
    return markets, matches, files


# --------------------------------------------------------------------------- feed: CSV


def _rows(text: str) -> list[list[str]]:
    return list(csv.reader(io.StringIO(text, newline="")))


def _write(rows: list[list[str]]) -> str:
    out = io.StringIO()
    csv.writer(out, lineterminator="\n").writerows(rows)
    return out.getvalue()


def _cell(text: str, row: int, column: str, value: str) -> str:
    rows = _rows(text)
    rows[row][rows[0].index(column)] = value
    return _write(rows)


def _cells(text: str, rows_idx: list[int], column: str, value: str) -> str:
    for r in rows_idx:
        text = _cell(text, r, column, value)
    return text


def _all(text: str, column: str, value: str) -> str:
    return _cells(text, list(range(1, len(_rows(text)))), column, value)


def _insert_raw(text: str, after_line: int, raw: str) -> str:
    lines = text.split("\n")
    return "\n".join([*lines[: after_line + 1], raw, *lines[after_line + 1 :]])


def csv_cases() -> list[Json]:
    base = (EXAMPLES / "mesa-feed-v1-exemplo.csv").read_text("utf-8")
    head = _rows(base)[0]
    match1 = list(range(1, 7))  # 6 linhas do 1.º jogo (3 mercados × sharp + bet365)

    def drop_column(text: str, column: str) -> str:
        rows = _rows(text)
        i = rows[0].index(column)
        return _write([r[:i] + r[i + 1 :] for r in rows])

    def extra_cells(text: str) -> str:
        rows = _rows(text)
        rows[3] = [*rows[3], "a", "b"]
        return _write(rows)

    def short_row(text: str) -> str:
        rows = _rows(text)
        rows[4] = rows[4][:-3]
        return _write(rows)

    def dup_target(text: str) -> str:
        rows = _rows(text)
        return _write([*rows[:3], rows[2], *rows[3:]])

    def unterminated(text: str) -> str:
        return text.rstrip("\n")[: text.rstrip("\n").rfind(",") + 1] + '"backfill_proxy_ts\n'

    def ah_as_ou(text: str) -> str:
        text = _cells(text, [3, 4], "market", "OU")
        text = _cells(text, [3, 4], "line", "2.50")
        return _cells(text, [3, 4], "outcomes", "over|under")

    def clock_skew(text: str, flag: str) -> str:
        text = _cell(text, 2, "source_ts_utc", "2026-01-07T18:31:00.000000Z")
        text = _cell(text, 2, "fetched_at_utc", "2026-01-07T18:30:00.000000Z")
        text = _cell(text, 2, "effective_ts_utc", "2026-01-07T18:31:00.000000Z")
        return _cell(text, 2, "quote_flags", flag)

    def model_cols(text: str, version: str) -> str:
        rows = _rows(text)
        i = rows[0].index
        for r in (1, 2):
            rows[r][i("p_model")] = rows[r][i("p_market_fair")]
            rows[r][i("p_used")] = rows[r][i("p_market_fair")]
            rows[r][i("p_source")] = "model"
            rows[r][i("market_flags")] = ""
            rows[r][i("market_model_version")] = version
        return _write(rows)

    def bad_odds_after_blank(text: str) -> str:
        return _insert_raw(_cell(text, 4, "odds", "abc"), 3, "")

    variants: dict[str, str] = {
        "base": base,
        "BOM e CRLF": "﻿" + base.replace("\n", "\r\n"),
        "linha vazia não conta (odds má depois)": bad_odds_after_blank(base),
        "linha só com espaços conta": _insert_raw(_cell(base, 4, "odds", "abc"), 3, "   "),
        "competition com vírgula (aspas)": _cells(base, match1, "competition", "PL, EN"),
        "home com quebra de linha + odds má depois": _cell(
            _cells(base, match1, "home", "Bourne\nmouth"), 8, "odds", "abc"
        ),
        "aspa no meio do campo": _cell(base, 2, "book", 'bet"365'),
        "odds inf": _cell(base, 2, "odds", "inf|3.6|3.3"),
        "odds com espaço interno": _cell(base, 2, "odds", "2.5 |3.6|3.3"),
        "odds 1_000": _cell(base, 2, "odds", "1_000|3.6|3.3"),
        "odds vazias no target": _cell(base, 2, "odds", ""),
        "odds 2 de 3": _cell(base, 2, "odds", "2.0|3.0"),
        "role outra": _cell(base, 2, "role", "outra"),
        "flag desconhecida": _cell(base, 4, "quote_flags", "inventada"),
        "book vazio": _cell(base, 2, "book", ""),
        "p_used diferente entre linhas": _cell(base, 2, "p_used", "0.5|0.3|0.2"),
        "p_used soma errada": _cells(base, [1, 2], "p_used", "0.5|0.3|0.3"),
        "outcomes a menos": _cells(base, [1, 2], "outcomes", "home|draw"),
        "market_flags com vazio": _cells(base, [1, 2], "market_flags", "model_missing|"),
        "p_model sem versão": model_cols(base, ""),
        "p_model com versão": model_cols(base, "poisson/1"),
        "devig Shin": _cells(base, [1, 2], "devig_method", "Shin"),
        "linha -1/4": _cells(base, [3, 4], "line", "-1/4"),
        "mercado ou": _cells(base, [5, 6], "market", "ou"),
        "dois sharp": _cell(base, 2, "role", "sharp"),
        "sem sharp": _cell(base, 1, "role", "target"),
        "casas alvo repetidas": dup_target(base),
        "mercados repetidos (2.5 = 2.50)": ah_as_ou(base),
        "home diferente em parte do jogo": _cells(base, [3, 4], "home", "Outra"),
        "casa = fora": _cells(base, match1, "away", "Bournemouth"),
        "kickoff diferente": _cell(base, 1, "kickoff_utc", "2026-01-07T19:31:00.000000Z"),
        "kickoff fora do formato": _cells(base, match1, "kickoff_utc", "2026-01-07T19:30:00Z"),
        "fetched com +00:00": _cell(base, 2, "fetched_at_utc", "2026-01-07T18:30:00.000000+00:00"),
        "clock skew coerente": clock_skew(base, "clock_skew"),
        "clock skew sem flag": clock_skew(base, ""),
        "generated diferente numa linha": _cell(
            base, 5, "generated_at_utc", "2026-01-07T19:00:01.000000Z"
        ),
        "schema_version 2": _all(base, "schema_version", "mesa-feed/2"),
        "config_hash inválido": _all(base, "config_hash", "sha256:xyz"),
        "model_version em branco": _all(base, "model_version", " "),
        "generated fora do formato": _all(base, "generated_at_utc", "2026-01-07T19:00:00Z"),
        "look-ahead": _all(base, "generated_at_utc", "2026-01-07T18:00:00.000000Z"),
        "sem coluna quote_flags": drop_column(base, "quote_flags"),
        "cabeçalho com espaço": base.replace("odds,", " odds,", 1),
        "coluna extra": _write([[*r, "x"] for r in _rows(base)]),
        "células a mais": extra_cells(base),
        "células a menos": short_row(base),
        "campo acima do limite": _cell(base, 2, "book", "x" * 140_000),
        "aspas por fechar no fim": unterminated(base),
        "vazio": "",
        "só cabeçalho": ",".join(head) + "\n",
    }  # fmt: skip
    cases = []
    for name, text in variants.items():
        try:
            report = read_feed_csv(text)
        except (FeedFormatError, CausalityViolationError) as exc:
            py = {"fatal": True, "kind": type(exc).__name__}
            cases.append({"name": name, "text": text, "py": py})
            continue
        cases.append({
            "name": name, "text": text,
            "py": {
                "fatal": False,
                "rejected": [r.locator for r in report.rejected],
                "matches": [
                    [m.match_id, m.home, [[k.market.value, k.line, [t.book for t in k.targets]]
                                          for k in m.markets]]
                    for m in report.feed.matches
                ],
            },
        })  # fmt: skip
    return cases


# --------------------------------------------------------------------------- modelo de golos

_OU_LINES = (0.5, 1.75, 2.0, 2.25, 2.5, 3.75)
_AH_LINES = (-2.75, -1.5, -1.0, -0.25, 0.0, 0.25, 0.75, 1.0, 2.5)


def dixon_coles_cases(rng: np.random.Generator) -> list[Json]:
    """Matrizes e mercados derivados (1X2, OU e AH, inteiras, meias e quartos)."""
    cases: list[Json] = []
    for i in range(60):
        lam = float(rng.uniform(0.15, 4.0))
        mu = float(rng.uniform(0.15, 4.0))
        rho, _ = feasible_rho(float(rng.uniform(-0.3, 0.3)), lam, mu)
        goals = (
            int(rng.integers(1, 31)) if i % 3 == 0 else grid_size(lam, mu, DEFAULT_TAIL_TOLERANCE)
        )
        sm = score_matrix(lam, mu, rho, max_goals=goals)
        markets: list[list[Any]] = [
            [
                "1X2",
                None,
                list(market_probabilities(sm, MarketKey(kind=MarketKind.ONE_X_TWO)).probabilities),
            ]
        ]
        for kind, lines in (
            (MarketKind.OVER_UNDER, _OU_LINES),
            (MarketKind.ASIAN_HANDICAP, _AH_LINES),
        ):
            for line in lines:
                try:
                    probs = market_probabilities(sm, MarketKey(kind=kind, line=line)).probabilities
                except ModelFitError:
                    continue  # sem massa fora do push (grelha mínima)
                markets.append([kind.value, line, list(probs)])
        cases.append({
            "lam": lam, "mu": mu, "rho": rho, "goals": goals,
            "matrix": sm.probabilities.ravel().tolist(), "tail": sm.tail_mass, "markets": markets,
        })  # fmt: skip
    for lam, mu, rho in ((2.0, 1.5, 0.4), (3.0, 0.5, -0.5), (0.5, 0.5, 1.0)):
        try:
            score_matrix(lam, mu, rho, max_goals=10)
            ok = True
        except ModelFitError:
            ok = False
        cases.append({"lam": lam, "mu": mu, "rho": rho, "goals": 10, "error": not ok})
    return cases


def pool_cases(rng: np.random.Generator) -> list[Json]:
    cases: list[Json] = []
    for i in range(80):
        size = 3 if i % 2 else 2
        a = rng.dirichlet(np.ones(size)).tolist()
        b = rng.dirichlet(np.ones(size)).tolist()
        if min(a) <= 1e-6 or min(b) <= 1e-6:
            continue
        w = (0.0, 1.0, float(rng.uniform()))[i % 3]
        cases.append({"a": a, "b": b, "w": w, "p": list(logarithmic_pool(a, b, w))})
    return cases


def quarter_cases() -> list[Json]:
    lines = [-2.75, -2.5, -2.25, -1.0, -0.75, -0.25, 0.0, 0.125, 0.25, 0.5, 0.75, 1.0, 1.25,
             2.5 + 1e-10, 2.25 + 1e-10, 2.25 + 1e-8, 3.75]  # fmt: skip
    return [{"line": x, "quarter": is_quarter_line(x)} for x in lines]


# --------------------------------------------------------------------------- mesa-feed/2


def _v2_market_mutations(kind: str) -> dict[str, Mutation]:
    def market_only(obj: Json) -> None:
        obj["blend"]["weight"] = 0.0
        obj["p_model"] = list(obj["p_market_fair"])
        obj["p_used"] = list(obj["p_market_fair"])
        obj["flags"] = sorted({*obj["flags"], "blend_market_only"})

    def shift_model(delta: float) -> Mutation:
        def apply(obj: Json) -> None:
            obj["p_model"][0] += delta
            obj["p_model"][1] -= delta
            obj["p_used"] = list(obj["p_model"])

        return apply

    def no_model(obj: Json) -> None:
        obj["p_model"] = None
        obj["model_version"] = None
        obj["p_used"] = list(obj["p_market_fair"])
        obj["p_source"] = "market_fair"
        obj["flags"] = sorted({*obj["flags"], "model_missing"})

    def flag(name: str) -> Mutation:
        return lambda o: o.__setitem__("flags", sorted({*o["flags"], name}))

    def unflag(name: str) -> Mutation:
        return lambda o: o.__setitem__("flags", [f for f in o["flags"] if f != name])

    def raw_shift(delta: float) -> Mutation:
        return lambda o: o["blend"]["p_model_raw"].__setitem__(
            0, o["blend"]["p_model_raw"][0] + delta
        )

    return {
        "v2 base": lambda o: None,
        "v2 blend null": _set("blend", None),
        "v2 blend ausente": _drop("blend"),
        "v2 blend campo extra": _set("blend.nota", 1),
        "v2 blend sem weight": _drop("blend.weight"),
        "v2 só mercado coerente": market_only,
        "v2 weight 0 sem flag": _both(market_only, unflag("blend_market_only")),
        "v2 flag só mercado com weight > 0": flag("blend_market_only"),
        "v2 oos_insufficient com blend": flag("oos_insufficient"),
        "v2 oos_insufficient sem blend": _both(no_model, flag("oos_insufficient")),
        "v2 p_model fora do pool 1e-11": shift_model(1e-11),
        "v2 p_model dentro do pool 1e-14": shift_model(1e-14),
        "v2 blend sem p_model": no_model,
        "v2 com kelly_binary_approx": flag("kelly_binary_approx"),
        "v2 sem kelly_binary_approx (regra do feed)": unflag("kelly_binary_approx"),
        "v2 weight 1.5": _set("blend.weight", 1.5),
        "v2 weight booleano": _set("blend.weight", True),
        "v2 weight texto": _set("blend.weight", "0.1"),
        "v2 oos_matches -1": _set("blend.oos_matches", -1),
        "v2 oos_matches 2.5": _set("blend.oos_matches", 2.5),
        "v2 oos_matches booleano": _set("blend.oos_matches", True),
        "v2 oos_skill -0.1": _set("blend.oos_skill", -0.1),
        "v2 model_freshness 0": _set("blend.model_freshness", 0.0),
        "v2 market_freshness 1.0001": _set("blend.market_freshness", 1.0001),
        "v2 tau_factor 0.99": _set("blend.tau_factor", 0.99),
        "v2 p_model_raw tamanho errado": lambda o: o["blend"]["p_model_raw"].append(0.1),
        "v2 p_model_raw soma fora 1e-8": raw_shift(1e-8),
        "v2 p_model_raw com 0": _set("blend.p_model_raw.0", 0.0),
    }  # fmt: skip


def _strip_v2(obj: Json) -> None:
    """p_model sem blend nem model continua válido na v2 (um modelo sem auditoria do blend)."""
    for match in obj["matches"]:
        match["model"] = None
        for market in match["markets"]:
            market.pop("blend")


def feed_v2_json_cases() -> tuple[list[Json], list[Json], list[Json]]:
    feed = json.loads((EXAMPLES / "mesa-feed-v2-exemplo.json").read_text("utf-8"))
    markets = []
    for base in feed["matches"][0]["markets"]:
        for name, mutate in _v2_market_mutations(base["market"]).items():
            obj = copy.deepcopy(base)
            mutate(obj)
            markets.append({"name": f"{base['market']} {base.get('line')}: {name}", "obj": obj,
                            "py": _verdict(FeedMarket, obj)})  # fmt: skip

    def scale(field: str, factor: float) -> Mutation:
        return lambda o: o["model"].__setitem__(field, o["model"][field] * factor)

    match_mutations: dict[str, Mutation] = {
        "v2 base": lambda o: None,
        "v2 model campo extra": _set("model.nota", 1),
        "v2 model sem rho": _drop("model.rho"),
        "v2 model null com blend": _set("model", None),
        "v2 rho 1.5": _set("model.rho", 1.5),
        "v2 rho -1 (τ inválido)": _set("model.rho", -1.0),
        "v2 max_goals 31": _set("model.max_goals", 31),
        "v2 max_goals 0": _set("model.max_goals", 0),
        "v2 max_goals texto": _set("model.max_goals", "14"),
        "v2 max_goals 10 (não reproduz)": _set("model.max_goals", 10),
        "v2 lambda_home 0": _set("model.lambda_home", 0.0),
        "v2 lambda adulterado 1%": scale("lambda_home", 1.01),
        "v2 lambda perturbado 1e-13": scale("lambda_home", 1.0 + 1e-13),
        "v2 rho adulterado": scale("rho", 0.5),
        "v2 fit naive": _set("model.fit_t_decision_utc", "2026-01-07T19:00:00"),
        "v2 flag de modelo desconhecida": _set("model.flags", ["xg_missing", "inventada"]),
        "v2 sem flags de modelo": _drop("model.flags"),
    }  # fmt: skip
    matches = []
    for name, mutate in match_mutations.items():
        obj = copy.deepcopy(feed["matches"][0])
        mutate(obj)
        matches.append({"name": name, "obj": obj, "py": _verdict(FeedMatch, obj)})

    def first_quarter(obj: Json) -> Json:
        for match in obj["matches"]:
            for market in match["markets"]:
                if is_quarter_line(market.get("line")):
                    return market  # type: ignore[no-any-return]
        raise AssertionError("o exemplo v2 tem de ter uma linha x.25/x.75")

    late = "2026-01-07T19:00:01Z"

    def tamper_lambda(obj: Json) -> None:
        obj["matches"][1]["model"]["lambda_home"] = 2.0

    file_mutations: dict[str, tuple[Mutation, bool]] = {
        "v2 base": (lambda o: None, False),
        "v2 rotulado mesa-feed/1": (_set("schema_version", "mesa-feed/1"), False),
        "v2 mesa-feed/3": (_set("schema_version", "mesa-feed/3"), False),
        "v2 ajuste posterior ao feed": (_set("matches.0.model.fit_t_decision_utc", late), False),
        "v2 quarto sem kelly": (lambda o: first_quarter(o).__setitem__("flags", []), False),
        "v2 lambda adulterado": (tamper_lambda, True),
        "v2 jogo sem model com blend": (_set("matches.2.model", None), True),
        "v2 jogos sem model nem blend": (_strip_v2, False),
    }  # fmt: skip
    files = []
    for name, (mutate, item) in file_mutations.items():
        obj = copy.deepcopy(feed)
        mutate(obj)
        text = json.dumps(obj)
        try:
            parsed = read_feed_json(text)
            py: Json = {"fatal": False, "matches": len(parsed.matches)}
        except (FeedFormatError, CausalityViolationError) as exc:
            py = {"fatal": True, "kind": type(exc).__name__}
        files.append({"name": name, "text": text, "py": py, "item": item})
    return markets, matches, files


def csv_v2_cases() -> list[Json]:
    base = (EXAMPLES / "mesa-feed-v2-exemplo.csv").read_text("utf-8")
    match1 = list(range(1, 7))

    def drop_column(text: str, column: str) -> str:
        rows = _rows(text)
        i = rows[0].index(column)
        return _write([r[:i] + r[i + 1 :] for r in rows])

    def scale_cell(text: str, rows_idx: list[int], column: str, factor: float) -> str:
        rows = _rows(text)
        i = rows[0].index(column)
        for r in rows_idx:
            rows[r][i] = repr(float(rows[r][i]) * factor)
        return _write(rows)

    def no_model(text: str) -> str:
        for column in ("match_model_version", "fit_t_decision_utc", "lambda_home", "lambda_away",
                       "rho", "max_goals", "match_model_flags"):  # fmt: skip
            text = _cells(text, match1, column, "")
        return text

    late_us = "2026-01-07T19:00:01.000000Z"
    no_raw = drop_column(base, "p_model_raw")
    variants: dict[str, str] = {
        "v2 base": base,
        "v2 lambda adulterado no 1.º jogo": scale_cell(base, match1, "lambda_home", 1.01),
        "v2 lambda diferente numa linha": scale_cell(base, [2], "lambda_home", 1.01),
        "v2 weight diferente numa linha": _cell(base, 2, "blend_weight", "0.2"),
        "v2 blend incompleto": _cells(base, [1, 2], "tau_factor", ""),
        "v2 oos_matches -1": _cells(base, [1, 2], "oos_matches", "-1"),
        "v2 max_goals 14.0": _cells(base, match1, "max_goals", "14.0"),
        "v2 rho texto": _cells(base, match1, "rho", "abc"),
        "v2 modelo incompleto": _cells(base, match1, "lambda_away", ""),
        "v2 jogo sem modelo com blend": no_model(base),
        "v2 kelly no 1X2": _cells(base, [1, 2], "market_flags", "kelly_binary_approx"),
        "v2 quarto sem kelly": _cells(base, [3, 4], "market_flags", ""),
        "v2 ajuste posterior ao feed": _cells(base, match1, "fit_t_decision_utc", late_us),
        "v2 rotulado mesa-feed/1": _all(base, "schema_version", "mesa-feed/1"),
        "v2 sem coluna tau_factor": drop_column(base, "tau_factor"),
        "v2 rotulado mesa-feed/1 sem p_model_raw": _all(no_raw, "schema_version", "mesa-feed/1"),
        "v1 com colunas v2 vazias": _write([
            [*r, *(list(FEED_CSV_COLUMNS_V2[len(FEED_CSV_COLUMNS):]) if i == 0 else [""] * 14)]
            for i, r in enumerate(_rows((EXAMPLES / "mesa-feed-v1-exemplo.csv").read_text("utf-8")))
        ]),
    }  # fmt: skip
    cases = []
    for name, text in variants.items():
        try:
            report = read_feed_csv(text)
        except (FeedFormatError, CausalityViolationError) as exc:
            cases.append({"name": name, "text": text,
                          "py": {"fatal": True, "kind": type(exc).__name__}})  # fmt: skip
            continue
        cases.append({
            "name": name, "text": text,
            "py": {
                "fatal": False,
                "rejected": [r.locator for r in report.rejected],
                "matches": [
                    [m.match_id, m.home, [[k.market.value, k.line, [t.book for t in k.targets]]
                                          for k in m.markets]]
                    for m in report.feed.matches
                ],
            },
        })  # fmt: skip
    return cases


# --------------------------------------------------------------------------- mesa-feed/3

DEMO: Final = "mesa-feed-demo-sintetico"


def _py_verdict(model: type[FeedMarket] | type[FeedMatch], obj: Json) -> Json:
    """Como :func:`_verdict`, mas a causalidade (fatal no leitor) também é um veredicto."""
    try:
        return _verdict(model, obj)
    except CausalityViolationError as exc:
        return {"ok": False, "causality": True, "why": str(exc)}


def _signal_market(feed: Json, kind: str) -> tuple[int, int]:
    for i, match in enumerate(feed["matches"]):
        for j, market in enumerate(match["markets"]):
            if any(sg["kind"] == kind for sg in market["moves"]["signals"]):
                return i, j
    raise AssertionError(f"o feed de demonstração tem de ter um sinal {kind}")


def _v3_market_mutations() -> dict[str, Mutation]:
    def sig(field: str, value: Any) -> Mutation:
        return _set(f"moves.signals.0.{field}", value)

    def flag(name: str) -> Mutation:
        return lambda o: o["moves"].__setitem__("flags", sorted({*o["moves"]["flags"], name}))

    def rlm_from_steam(soft: float | None) -> Mutation:
        return _both(sig("kind", "rlm"), sig("soft_shift", soft))

    return {
        "v3 base": lambda o: None,
        "v3 moves null": _set("moves", None),
        "v3 moves ausente": _drop("moves"),
        "v3 moves campo extra": _set("moves.nota", 1),
        "v3 moves_version ausente (default)": _drop("moves.moves_version"),
        "v3 moves_version errada": _set("moves.moves_version", "moves/2"),
        "v3 snapshots -1": _set("moves.snapshots", -1),
        "v3 snapshots 2.5": _set("moves.snapshots", 2.5),
        "v3 snapshots booleano": _set("moves.snapshots", True),
        "v3 snapshots 0 com datas": _set("moves.snapshots", 0),
        "v3 lookback 0": _set("moves.lookback_hours", 0.0),
        "v3 lookback booleano": _set("moves.lookback_hours", True),
        "v3 lookback curto (cotação fora da janela)": _set("moves.lookback_hours", 1.0),
        "v3 sem first_ts": _drop("moves.first_ts_utc"),
        "v3 first depois de last": lambda o: o["moves"].__setitem__(
            "first_ts_utc", o["moves"]["last_ts_utc"].replace("18:50", "18:55")),
        "v3 last depois de t_decision (causalidade)": _set(
            "moves.last_ts_utc", "2026-01-07T19:00:01.000000Z"),
        "v3 t_decision naive": _set("moves.t_decision_utc", "2026-01-07T19:00:00"),
        "v3 sharp_books desordenadas": _set("moves.sharp_books", ["sharp_b", "sharp_a"]),
        "v3 soft_books repetidas": _set("moves.soft_books", ["soft_a", "soft_a"]),
        "v3 casa sharp e soft": _set("moves.soft_books", ["sharp_b", "soft_a"]),
        "v3 sharp_books com espaços (trim)": _set("moves.sharp_books", [" sharp_a", "sharp_b "]),
        "v3 insuficiente com sharp": flag("moves_insufficient_data"),
        "v3 sem sharp e sem flag": _both(_set("moves.sharp_books", []), _set("moves.signals", [])),
        "v3 sem sharp com flag": _both(_set("moves.sharp_books", []), _set("moves.signals", []),
                                       flag("moves_insufficient_data")),
        "v3 flag desconhecida": flag("inventada"),
        "v3 sinal kind desconhecido": sig("kind", "drift"),
        "v3 sinal outcome fora do mercado": sig("outcome", "over"),
        "v3 sinal outcome com espaços (trim)": lambda o: o["moves"]["signals"][0].__setitem__(
            "outcome", f" {o['moves']['signals'][0]['outcome']} "),
        "v3 sinal fim = início": lambda o: o["moves"]["signals"][0].__setitem__(
            "end_utc", o["moves"]["signals"][0]["start_utc"]),
        "v3 sinal antes do primeiro instante": sig("start_utc", "2026-01-05T00:00:00Z"),
        "v3 sinal books desordenados": sig("books", ["sharp_b", "sharp_a"]),
        "v3 sinal books vazio": sig("books", []),
        "v3 sinal book que não é sharp": sig("books", ["sharp_a", "soft_a"]),
        "v3 sinal sharp_shift 0": sig("sharp_shift", 0.0),
        "v3 sinal sharp_shift 1.5": sig("sharp_shift", 1.5),
        "v3 sinal soft_shift -1.5": sig("soft_shift", -1.5),
        "v3 sinal intensity 1.2": sig("intensity", 1.2),
        "v3 sinal consistency -0.1": sig("consistency", -0.1),
        "v3 sinal campo extra": sig("nota", 1),
        "v3 sinal sem intensity": _drop("moves.signals.0.intensity"),
        "v3 steam sem soft_shift": _drop("moves.signals.0.soft_shift"),
        "v3 rlm com soft_shift positivo": rlm_from_steam(0.01),
        "v3 rlm sem soft_shift": rlm_from_steam(None),
        "v3 rlm com soft_shift negativo": rlm_from_steam(-0.02),
    }  # fmt: skip


def _strip_model(match: Json) -> None:
    """Jogo v3 sem modelo: sem blend, sem bases λ no contexto e p_used = p justa."""
    match["model"] = None
    match["context"]["lambda_home_base"] = None
    match["context"]["lambda_away_base"] = None
    for market in match["markets"]:
        market.pop("blend", None)
        market["p_model"] = None
        market["model_version"] = None
        market["p_used"] = list(market["p_market_fair"])
        market["p_source"] = "market_fair"
        flags = {*market["flags"], "model_missing"}
        if is_quarter_line(market.get("line")):
            flags.add("kelly_binary_approx")
        market["flags"] = sorted(flags)


def _v3_match_mutations() -> dict[str, Mutation]:
    def team(side: str, field: str, value: Any) -> Mutation:
        return _set(f"context.{side}.{field}", value)

    def team_flags(side: str, *flags: str) -> Mutation:
        return lambda o: o["context"][side].__setitem__(
            "flags", sorted({*o["context"][side]["flags"], *flags})
        )

    def scale_base(field: str, factor: float) -> Mutation:
        return lambda o: o["context"].__setitem__(field, o["context"][field] * factor)

    def moves_at_kickoff(o: Json) -> None:
        mv = o["markets"][0]["moves"]
        mv["t_decision_utc"] = o["kickoff_utc"]
        mv["lookback_hours"] = 100.0

    def bases_without_model(o: Json) -> None:
        bases = (o["context"]["lambda_home_base"], o["context"]["lambda_away_base"])
        _strip_model(o)
        o["context"]["lambda_home_base"], o["context"]["lambda_away_base"] = bases

    return {
        "v3 base": lambda o: None,
        "v3 context null (com modelo)": _set("context", None),
        "v3 context campo extra": _set("context.nota", 1),
        "v3 context_version errada": _set("context.context_version", "context/2"),
        "v3 context_version ausente (default)": _drop("context.context_version"),
        "v3 window_days 0": _set("context.window_days", 0),
        "v3 window_days 61": _set("context.window_days", 61),
        "v3 window_days 2.5": _set("context.window_days", 2.5),
        "v3 t_decision = kickoff (causalidade)": lambda o: o["context"].__setitem__(
            "t_decision_utc", o["kickoff_utc"]),
        "v3 t_decision depois do kickoff (causalidade)": _set(
            "context.t_decision_utc", "2026-01-11T00:00:00Z"),
        "v3 t_decision naive": _set("context.t_decision_utc", "2026-01-07T19:00:00"),
        "v3 λ base adulterado 1e-9": scale_base("lambda_home_base", 1.0 + 1e-9),
        "v3 λ base perturbado 1e-15": scale_base("lambda_away_base", 1.0 + 1e-15),
        "v3 só lambda_home_base": _set("context.lambda_away_base", None),
        "v3 bases ausentes com modelo": _both(_drop("context.lambda_home_base"),
                                              _drop("context.lambda_away_base")),
        "v3 sem modelo nem bases": _strip_model,
        "v3 bases sem modelo": bases_without_model,
        "v3 lambda_home_base 0": _set("context.lambda_home_base", 0.0),
        "v3 casa viaja": team("home", "travel_km", 10.0),
        "v3 casa sem viagem conhecida": _both(team("home", "travel_km", None),
                                              team_flags("home", "travel_unknown")),
        "v3 fora sem viagem e sem flag": team("away", "travel_km", None),
        "v3 fora sem viagem com flag": _both(team("away", "travel_km", None),
                                             team_flags("away", "travel_unknown")),
        "v3 travel_unknown com distância": team_flags("away", "travel_unknown"),
        "v3 onze confirmado com flag": team_flags("home", "lineup_unconfirmed"),
        "v3 lineup_confirmed texto": team("home", "lineup_confirmed", "true"),
        "v3 lineup_confirmed 1": team("home", "lineup_confirmed", 1),
        "v3 ausências vazias sem flag": team("home", "absent_minutes_share", None),
        "v3 ausências vazias com flag": _both(team("home", "absent_attack_share", None),
                                              team_flags("home", "player_data_missing")),
        "v3 player_data_missing com dados": team_flags("home", "player_data_missing"),
        "v3 fatigue 1.5": team("away", "fatigue", 1.5),
        "v3 attack_multiplier 0": team("home", "attack_multiplier", 0.0),
        "v3 defence_multiplier -1": team("away", "defence_multiplier", -1.0),
        "v3 matches_window -1": team("home", "matches_window", -1),
        "v3 matches_window 2.5": team("home", "matches_window", 2.5),
        "v3 rest_hours -1": team("home", "rest_hours", -1.0),
        "v3 rest_hours null": team("home", "rest_hours", None),
        "v3 sem chave rest_hours": _drop("context.home.rest_hours"),
        "v3 team_id igual": lambda o: o["context"]["away"].__setitem__(
            "team_id", o["context"]["home"]["team_id"]),
        "v3 team_id com espaços iguais": lambda o: o["context"]["away"].__setitem__(
            "team_id", f" {o['context']['home']['team_id']} "),
        "v3 flag de contexto desconhecida": team_flags("away", "inventada"),
        "v3 flag de contexto de outra camada (aceite)": team_flags("away", "stale"),
        "v3 team campo extra": team("home", "nota", 1),
        "v3 movimentos com t_decision no kickoff (causalidade)": moves_at_kickoff,
    }  # fmt: skip


def _feed_verdict(text: str) -> Json:
    try:
        parsed = read_feed_json(text)
        return {"fatal": False, "matches": len(parsed.matches), "synthetic": parsed.synthetic}
    except (FeedFormatError, CausalityViolationError) as exc:
        return {"fatal": True, "kind": type(exc).__name__}


def feed_v3_json_cases() -> tuple[list[Json], list[Json], list[Json]]:
    demo = json.loads((EXAMPLES / f"{DEMO}.json").read_text("utf-8"))
    markets = []
    for kind in ("steam", "rlm"):
        i, j = _signal_market(demo, kind)
        base = demo["matches"][i]["markets"][j]
        for name, mutate in _v3_market_mutations().items():
            if kind == "rlm" and "rlm" in name:
                continue
            obj = copy.deepcopy(base)
            mutate(obj)
            markets.append({"name": f"{kind} {base['market']} {base.get('line')}: {name}",
                            "obj": obj, "py": _py_verdict(FeedMarket, obj)})  # fmt: skip
    matches = []
    confirmed = next(m for m in demo["matches"] if m["context"]["home"]["lineup_confirmed"])
    for name, mutate in _v3_match_mutations().items():
        obj = copy.deepcopy(confirmed)
        mutate(obj)
        matches.append({"name": name, "obj": obj, "py": _py_verdict(FeedMatch, obj)})

    late = "2026-01-07T19:00:01Z"

    def quarter(obj: Json, i: int = 0) -> Json:
        return next(m for m in obj["matches"][i]["markets"] if is_quarter_line(m.get("line")))

    def strip_first(obj: Json) -> None:
        _strip_model(obj["matches"][0])

    def strip_first_no_kelly(obj: Json) -> None:
        _strip_model(obj["matches"][0])
        q = quarter(obj)
        q["flags"] = [f for f in q["flags"] if f != "kelly_binary_approx"]

    def tamper_base(obj: Json) -> None:
        obj["matches"][1]["context"]["lambda_home_base"] *= 1.01

    def kelly_with_model(obj: Json) -> None:
        q = quarter(obj)
        q["flags"] = sorted({*q["flags"], "kelly_binary_approx"})

    def v3_context_in(obj: Json) -> None:
        obj["matches"][0]["context"] = demo["matches"][0]["context"]

    def v3_moves_in(obj: Json) -> None:
        obj["matches"][0]["markets"][0]["moves"] = demo["matches"][0]["markets"][0]["moves"]

    late_context = _set("matches.0.context.t_decision_utc", late)

    v2 = json.loads((EXAMPLES / "mesa-feed-v2-exemplo.json").read_text("utf-8"))
    v1 = json.loads((EXAMPLES / "mesa-feed-v1-exemplo.json").read_text("utf-8"))
    real = (EXAMPLES / "mesa-feed-exemplo.json").read_text("utf-8")
    variants: list[tuple[str, Json | str, Mutation, bool]] = [
        ("v3 demo base", demo, lambda o: None, False),
        ("v3 real (exemplo)", real, lambda o: None, False),
        ("v3 synthetic ausente (default false)", demo, _drop("synthetic"), False),
        ("v3 synthetic texto", demo, _set("synthetic", "true"), False),
        ("v3 synthetic 1", demo, _set("synthetic", 1), False),
        ("v3 rotulado mesa-feed/2", demo, _set("schema_version", "mesa-feed/2"), False),
        ("v3 rotulado mesa-feed/1", demo, _set("schema_version", "mesa-feed/1"), False),
        ("v3 contexto posterior ao feed", demo, late_context, False),
        ("v3 movimentos posteriores ao feed", demo,
         _set("matches.0.markets.0.moves.t_decision_utc", late), False),
        ("v3 quarto com kelly e modelo", demo, kelly_with_model, False),
        ("v3 jogo sem modelo (quarto com kelly)", demo, strip_first, False),
        ("v3 jogo sem modelo e quarto sem kelly", demo, strip_first_no_kelly, False),
        ("v3 λ base adulterado num jogo", demo, tamper_base, True),
        ("v2 com synthetic true", v2, _set("synthetic", True), False),
        ("v2 com synthetic false", v2, _set("synthetic", False), False),
        ("v2 com context num jogo", v2, v3_context_in, False),
        ("v2 com moves num mercado", v2, v3_moves_in, False),
        ("v1 com synthetic false", v1, _set("synthetic", False), False),
        ("v1 com context null", v1, _set("matches.0.context", None), False),
    ]  # fmt: skip
    files = []
    for name, base_obj, mutate, item in variants:
        if isinstance(base_obj, str):
            text = base_obj
        else:
            obj = copy.deepcopy(base_obj)
            mutate(obj)
            text = json.dumps(obj)
        files.append({"name": name, "text": text, "py": _feed_verdict(text), "item": item})
    return markets, matches, files


def csv_v3_cases() -> list[Json]:
    base = (EXAMPLES / f"{DEMO}.csv").read_text("utf-8")
    real = (EXAMPLES / "mesa-feed-exemplo.csv").read_text("utf-8")
    rows = _rows(base)
    col = {name: i for i, name in enumerate(rows[0])}
    first_match = [
        i for i in range(1, len(rows)) if rows[i][col["match_id"]] == rows[1][col["match_id"]]
    ]
    first_market = [i for i in first_match if rows[i][col["market"]] == rows[1][col["market"]]
                    and rows[i][col["line"]] == rows[1][col["line"]]]  # fmt: skip

    def drop_column(text: str, column: str) -> str:
        table = _rows(text)
        i = table[0].index(column)
        return _write([r[:i] + r[i + 1 :] for r in table])

    def edit_json(text: str, rows_idx: list[int], column: str, edit: Callable[[Json], None]) -> str:
        table = _rows(text)
        i = table[0].index(column)
        for r in rows_idx:
            obj = json.loads(table[r][i])
            edit(obj)
            table[r][i] = json.dumps(obj, separators=(",", ":"), sort_keys=True)
        return _write(table)

    def scale_base(obj: Json) -> None:
        obj["lambda_home_base"] *= 1.01

    def late_last(obj: Json) -> None:
        obj["last_ts_utc"] = "2026-01-07T19:00:01.000000Z"

    v2 = (EXAMPLES / "mesa-feed-v2-exemplo.csv").read_text("utf-8")
    v2_rows = _rows(v2)
    ctx, mv = "context_json", "moves_json"
    v2_false = _write([[*r, "synthetic" if i == 0 else "false"] for i, r in enumerate(v2_rows)])
    variants: dict[str, str] = {
        "v3 demo base": base,
        "v3 real (exemplo)": real,
        "v3 synthetic misto": _cell(base, 2, "synthetic", "false"),
        "v3 synthetic TRUE": _all(base, "synthetic", "TRUE"),
        "v3 synthetic vazio": _all(base, "synthetic", ""),
        "v3 sem coluna moves_json": drop_column(base, "moves_json"),
        "v3 sem coluna synthetic": drop_column(base, "synthetic"),
        "v3 context_json inválido no 1.º jogo": _cells(base, first_match, ctx, "{nope"),
        "v3 context_json vazio no 1.º jogo (sem contexto)": _cells(base, first_match, ctx, ""),
        "v3 context_json diferente numa linha": edit_json(base, [first_match[1]], ctx, scale_base),
        "v3 λ base adulterado no 1.º jogo": edit_json(base, first_match, ctx, scale_base),
        "v3 moves_json inválido num mercado": _cells(base, first_market, mv, "[1,"),
        "v3 moves_json vazio num mercado": _cells(base, first_market, mv, ""),
        "v3 moves_json diferente numa linha": _cell(base, first_market[1], mv, "{}"),
        "v3 moves causalidade": edit_json(base, first_market, mv, late_last),
        "v3 rotulado mesa-feed/2": _all(base, "schema_version", "mesa-feed/2"),
        "v2 com synthetic false": v2_false,
        "v2 com colunas v3 vazias": _write([
            [*r, *(["synthetic", "context_json", "moves_json"] if i == 0 else ["", "", ""])]
            for i, r in enumerate(v2_rows)
        ]),
    }  # fmt: skip
    cases = []
    for name, text in variants.items():
        try:
            report = read_feed_csv(text)
        except (FeedFormatError, CausalityViolationError) as exc:
            cases.append({"name": name, "text": text,
                          "py": {"fatal": True, "kind": type(exc).__name__}})  # fmt: skip
            continue
        cases.append({
            "name": name, "text": text,
            "py": {
                "fatal": False, "synthetic": report.feed.synthetic,
                "rejected": [r.locator for r in report.rejected],
                "matches": [
                    [m.match_id, m.context is not None,
                     [[k.market.value, k.line, k.moves is not None] for k in m.markets]]
                    for m in report.feed.matches
                ],
            },
        })  # fmt: skip
    return cases


def _distribution(rng: np.random.Generator) -> SettlementDistribution:
    """Distribuição de liquidação aleatória (com zeros), normalizada como no Python."""
    weights = rng.dirichlet(np.full(5, 0.8))
    weights[rng.uniform(size=5) < 0.25] = 0.0
    if weights.sum() == 0.0:
        weights[4] = 1.0
    total = float(weights.sum())
    values = [float(w) / total for w in weights]
    return SettlementDistribution(*values)


def _dist_json(d: SettlementDistribution) -> Json:
    return {"win": d.win, "halfWin": d.half_win, "void": d.void, "halfLoss": d.half_loss,
            "loss": d.loss}  # fmt: skip


def quarter_kelly_cases(rng: np.random.Generator) -> tuple[list[Json], list[Json], list[Json]]:
    """Kelly E[log] sobre a distribuição: bit a bit com distribuições explícitas; com tolerância
    a partir de (λ, μ, ρ), porque a grelha do Python e a do JS só coincidem a ~1e-15."""
    raw: list[Json] = []
    for _ in range(400):
        dist = _distribution(rng)
        odds = float(1.01 + rng.exponential(1.2))
        try:
            kelly: float | None = kelly_distribution(dist, odds)
            error = None
        except InvalidRiskConfigError as exc:
            kelly, error = None, str(exc)
        raw.append({"dist": _dist_json(dist), "odds": odds, "kelly": kelly, "error": error,
                    "slope0": log_growth_slope(dist, odds, 0.0)})  # fmt: skip
    sized: list[Json] = []
    events, rounds, dirs = ["E1", "E2", "E3"], ["R1", "R2"], [None, "OVER", "UNDER"]
    while len(sized) < 400:
        dist = _distribution(rng)
        if dist.winning_share <= 0.0 or dist.losing_share <= 0.0:
            continue
        cfg = _config(rng)
        open_positions = [
            OpenPosition(event_id=str(rng.choice(events)), round_id=str(rng.choice(rounds)),
                         stake_pct=float(rng.uniform(0.0, 0.03)),
                         direction_key=dirs[int(rng.integers(3))])
            for _ in range(int(rng.integers(0, 6)))
        ]  # fmt: skip
        cand = BetCandidate("novo", str(rng.choice(events)), str(rng.choice(rounds)),
                            float(rng.uniform(0.05, 0.95)), float(1.01 + rng.exponential(1.2)),
                            dirs[int(rng.integers(3))])  # fmt: skip
        tilted = tilt_distribution(dist, cand.p_model)
        d = size_new_bet_distribution(cand, dist, open_positions, cfg)
        sized.append({
            "dist": _dist_json(dist), "tilted": _dist_json(tilted),
            "cfg": {"alpha": cfg.alpha, "max_stake_pct": cfg.max_stake_pct,
                    "max_event_pct": cfg.max_event_pct, "max_round_pct": cfg.max_round_pct,
                    "rho_event": cfg.rho_event, "rho_round": cfg.rho_round,
                    "rho_direction": cfg.rho_direction},
            "cand": {"p": cand.p_model, "odds": cand.odds_exec, "event_id": cand.event_id,
                     "round": cand.round_id, "direction": cand.direction_key or ""},
            "open": [{"event_id": o.event_id, "round": o.round_id,
                      "direction": o.direction_key or "", "stake_pct": o.stake_pct}
                     for o in open_positions],
            "out": {"ev": d.expected_value, "kellyFull": d.kelly_full,
                    "kellyFrac": d.kelly_fractional, "corr": d.correlation_factor,
                    "stakePct": d.stake_pct, "usedEvent": d.used_event_pct,
                    "usedRound": d.used_round_pct,
                    "adjustments": [a.value for a in d.adjustments]},
        })  # fmt: skip
    from_model: list[Json] = []
    for _ in range(120):
        lam, mu = float(rng.uniform(0.4, 3.2)), float(rng.uniform(0.3, 2.8))
        rho, _ = feasible_rho(float(rng.uniform(-0.15, 0.1)), lam, mu)
        goals = grid_size(lam, mu, DEFAULT_TAIL_TOLERANCE)
        line = float(rng.choice([-2.25, -1.75, -1.25, -0.75, -0.25, 0.25, 0.75, 1.25, 1.75]))
        kind = MarketKind.ASIAN_HANDICAP if rng.uniform() < 0.6 else MarketKind.OVER_UNDER
        if kind is MarketKind.OVER_UNDER:
            line = float(rng.choice([0.75, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75]))
        key = MarketKey(kind=kind, line=line)
        matrix = score_matrix(lam, mu, rho, max_goals=goals)
        idx = int(rng.integers(2))
        dist = selection_distribution(matrix, key, idx)
        p = float(np.clip(dist.no_push_probability + rng.normal(0.0, 0.03), 0.02, 0.98))
        odds = float(1.05 + rng.exponential(1.0))
        cand = BetCandidate("novo", "E", "R", p, odds, None)
        d = size_new_bet_distribution(cand, dist, [], KellyConfig())
        from_model.append({
            "lam": lam, "mu": mu, "rho": rho, "goals": goals, "market": kind.value,
            "line": line, "idx": idx, "p": p, "odds": odds, "dist": _dist_json(dist),
            "kellyFull": d.kelly_full, "stakePct": d.stake_pct,
            "binary": size_new_bet(cand, [], KellyConfig()).kelly_full,
        })  # fmt: skip
    return raw, sized, from_model


def _cfg_json(cfg: KellyConfig) -> Json:
    return {"alpha": cfg.alpha, "max_stake_pct": cfg.max_stake_pct,
            "max_event_pct": cfg.max_event_pct, "max_round_pct": cfg.max_round_pct,
            "rho_event": cfg.rho_event, "rho_round": cfg.rho_round,
            "rho_direction": cfg.rho_direction}  # fmt: skip


def _event_key(match: FeedMatch) -> tuple[str, str]:
    """Chaves das fixtures: o jogo e o dia (2.º campo do match_id) como «jornada»."""
    return match.match_id, match.match_id.split(":")[1]


def _bumped_feed(rng: np.random.Generator, base: Json) -> Json:
    """Demo com odds alvo aleatórias e casas extra (os alvos não entram nos invariantes)."""
    feed = copy.deepcopy(base)
    for match in feed["matches"]:
        for market in match["markets"]:
            targets = []
            for target in market["targets"]:
                if rng.uniform() < 0.15:
                    continue
                target["odds"] = [
                    max(1.01, round(o * float(rng.uniform(0.9, 1.22)), 3)) for o in target["odds"]
                ]
                targets.append(target)
            if targets and rng.uniform() < 0.5:
                extra = copy.deepcopy(targets[0])
                extra["book"] = "casa_extra"
                extra["odds"] = [max(1.01, round(o * float(rng.uniform(0.95, 1.15)), 3))
                                 for o in extra["odds"]]  # fmt: skip
                if rng.uniform() < 0.3:
                    extra["odds"] = list(targets[0]["odds"])  # empate de odds: casa de nome menor
                targets.append(extra)
            market["targets"] = targets
    return feed


def _positions(rng: np.random.Generator, feed: Any) -> list[Position]:
    keys = [_event_key(m) for m in feed.matches]
    out: list[Position] = []
    for _ in range(int(rng.integers(0, 6))):
        picks = rng.choice(len(keys), size=int(rng.integers(1, 4)), replace=False)
        chosen = [keys[int(i)] for i in picks]
        out.append(Position(
            event_ids=tuple(dict.fromkeys(e for e, _ in chosen)),
            round_ids=tuple(dict.fromkeys(r for _, r in chosen)),
            stake_pct=float(rng.uniform(0.0, 0.02)),
            direction_key=None,
        ))  # fmt: skip
    return out


def _position_json(x: Position) -> Json:
    return {"events": list(x.event_ids), "rounds": list(x.round_ids), "stake_pct": x.stake_pct,
            "direction": x.direction_key or ""}  # fmt: skip


def _prefs(rng: np.random.Generator, books: list[str]) -> Preferences:
    cfg = _config(rng)
    while cfg.max_event_pct < 0.015:
        cfg = _config(rng)
    chosen = tuple(b for b in books if rng.uniform() < 0.5) if rng.uniform() < 0.7 else ()
    return Preferences(
        books=chosen,
        min_ev=float(rng.choice([0.0, 0.01, 0.02, 0.05])),
        config=cfg,
        multiple_config=MultipleConfig(alpha=float(rng.uniform(0.05, 0.15)),
                                       max_stake_pct=float(rng.uniform(0.005, 0.015))),
    )  # fmt: skip


def opportunities_cases(rng: np.random.Generator) -> list[Json]:
    """Cartões e múltiplas automáticas sobre variações da demo v3 e do exemplo v2."""
    bases = [json.loads((EXAMPLES / name).read_text()) for name in
             ("mesa-feed-demo-sintetico.json", "mesa-feed-v2-exemplo.json")]  # fmt: skip
    cases: list[Json] = []
    for n in range(80):
        raw = _bumped_feed(rng, bases[n % 2])
        text = json.dumps(raw)
        feed = read_feed_json(text)
        books = sorted({t.book for m in feed.matches for k in m.markets for t in k.targets})
        prefs = _prefs(rng, books)
        positions = _positions(rng, feed)
        recs = recommend(feed, prefs, positions, _event_key)
        mults = auto_multiples(feed, prefs, positions, _event_key)
        cfg = prefs.config
        cases.append({
            "text": text,
            "prefs": {"books": list(prefs.books), "min_ev": prefs.min_ev,
                      "cfg": _cfg_json(cfg),
                      "mcfg": {"alpha": prefs.multiple_config.alpha,
                               "max_stake_pct": prefs.multiple_config.max_stake_pct}},
            "positions": [_position_json(x) for x in positions],
            "recs": [{
                "match_id": r.match_id, "market": r.market.value, "line": r.line,
                "outcome_index": r.outcome_index, "outcome": r.outcome, "selection": r.selection,
                "market_label": r.market_label, "mode": r.mode, "book": r.book, "odds": r.odds,
                "p_used": r.p_used, "p_implied": r.p_implied, "edge": r.edge,
                "ev": r.expected_value, "min_odds": r.min_odds, "stake_pct": r.stake_pct,
                "kelly_mode": r.kelly_mode, "adjustments": list(r.adjustments),
                "growth": r.growth, "confidence": r.confidence, "reasons": list(r.reasons),
                "ref_book": r.ref_book, "ref_odds": r.ref_odds, "ref_ev": r.ref_expected_value,
                "event_id": r.event_id, "round": r.round_id,
            } for r in recs],
            "multiples": [{
                "book": s.decision.multiple.book,
                "legs": [leg.match_id for leg in s.decision.multiple.legs],
                "selections": list(s.selections), "p": s.decision.multiple.p,
                "odds": s.decision.multiple.odds, "ev": s.decision.multiple.expected_value,
                "kellyFull": s.decision.multiple.kelly_full,
                "kellyFrac": s.decision.kelly_fractional, "corr": s.decision.correlation_factor,
                "stakePct": s.decision.stake_pct,
                "adjustments": [a.value for a in s.decision.adjustments], "growth": s.growth,
            } for s in mults],
        })  # fmt: skip
    return cases


def multiple_cases(rng: np.random.Generator) -> list[Json]:
    """Múltiplas aleatórias (válidas e inválidas) e dimensionamento bit a bit."""
    teams = [f"T{i}" for i in range(40)]
    events = [f"E{i}" for i in range(12)]
    rounds = ["R1", "R2", "R3"]
    out: list[Json] = []
    for _ in range(500):
        legs = []
        for _ in range(int(rng.integers(1, 7))):
            a, b = rng.choice(len(teams), size=2, replace=False)
            event = str(rng.choice(events))
            legs.append(Leg(
                match_id=f"m-{event}", event_id=event, round_id=str(rng.choice(rounds)),
                teams=(teams[int(a)], teams[int(b)]),
                book="casa" if rng.uniform() < 0.9 else "outra",
                line=float(rng.choice([2.5, 0.5, -1.0, 0.25])) if rng.uniform() < 0.3 else None,
                p=float(rng.uniform(0.2, 0.85)), odds=float(1.05 + rng.exponential(1.2)),
            ))  # fmt: skip
        cfg = _config(rng)
        while cfg.max_event_pct < 0.015:
            cfg = _config(rng)
        mcfg = MultipleConfig(alpha=float(rng.uniform(0.05, 0.3)),
                              max_stake_pct=float(rng.uniform(0.002, 0.015)))  # fmt: skip
        positions = [
            Position(
                event_ids=tuple(dict.fromkeys(str(e) for e in rng.choice(events, size=2))),
                round_ids=tuple(dict.fromkeys(str(r) for r in rng.choice(rounds, size=2))),
                stake_pct=float(rng.uniform(0.0, 0.03)),
            )
            for _ in range(int(rng.integers(0, 6)))
        ]  # fmt: skip
        problem = multiple_problem(legs)
        case: Json = {
            "legs": [{"match_id": leg.match_id, "event_id": leg.event_id, "round": leg.round_id,
                      "teams": list(leg.teams), "book": leg.book, "line": leg.line, "p": leg.p,
                      "odds": leg.odds} for leg in legs],
            "cfg": {"alpha": cfg.alpha, "max_stake_pct": cfg.max_stake_pct,
                    "max_event_pct": cfg.max_event_pct, "max_round_pct": cfg.max_round_pct,
                    "rho_event": cfg.rho_event, "rho_round": cfg.rho_round,
                    "rho_direction": cfg.rho_direction},
            "mcfg": {"alpha": mcfg.alpha, "max_stake_pct": mcfg.max_stake_pct},
            "positions": [_position_json(x) for x in positions],
            "problem": problem,
        }  # fmt: skip
        if problem is None:
            try:
                m = multiple_of(legs)
            except InvalidPortfolioError as exc:
                case["error"] = str(exc)
            else:
                d = size_multiple(m, positions, cfg, mcfg)
                case["out"] = {"p": m.p, "odds": m.odds, "ev": m.expected_value,
                               "kellyFull": m.kelly_full, "kellyFrac": d.kelly_fractional,
                               "corr": d.correlation_factor, "stakePct": d.stake_pct,
                               "adjustments": [a.value for a in d.adjustments]}  # fmt: skip
        stake = float(rng.uniform(1.0, 50.0))
        results = [str(rng.choice(["win", "win", "void", "loss"])) for _ in legs]
        pnl = settle_multiple(stake, [leg.odds for leg in legs], results)
        case["settle"] = {"stake": stake, "results": results, "pnl": pnl}
        projected = project_positions(positions, "E0", "R1")
        case["projected"] = [{"event_id": o.event_id, "round": o.round_id,
                              "direction": o.direction_key or "", "stake_pct": o.stake_pct}
                             for o in projected]  # fmt: skip
        out.append(case)
    return out


def main(out: Path) -> None:
    rng = np.random.default_rng(20_261_210)
    devig_cases, kelly_cases = devig_and_kelly(rng)
    seq = sequential(rng)
    settle, clv, counts = settlement_and_clv(rng)
    iso, strict = timestamps()
    markets, matches, files = feed_json_cases()
    csv_feed = csv_cases()
    dc = dixon_coles_cases(rng)
    pool = pool_cases(rng)
    markets2, matches2, files2 = feed_v2_json_cases()
    csv2 = csv_v2_cases()
    markets3, matches3, files3 = feed_v3_json_cases()
    csv3 = csv_v3_cases()
    raw_kelly, sized_kelly, model_kelly = quarter_kelly_cases(np.random.default_rng(20_261_211))
    opportunities = opportunities_cases(np.random.default_rng(20_261_212))
    multiples = multiple_cases(np.random.default_rng(20_261_213))
    out.write_text(json.dumps({
        "dc": dc, "pool": pool, "quarter": quarter_cases(), "feed_markets_v2": markets2,
        "feed_matches_v2": matches2, "feed_files_v2": files2, "feed_csv_v2": csv2,
        "csv_columns_v2": list(FEED_CSV_COLUMNS_V2), "csv_columns_v3": list(FEED_CSV_COLUMNS_V3),
        "feed_markets_v3": markets3, "feed_matches_v3": matches3, "feed_files_v3": files3,
        "feed_csv_v3": csv3, "kelly_dist": raw_kelly, "kelly_dist_sized": sized_kelly,
        "kelly_dist_model": model_kelly, "opportunities": opportunities, "multiples": multiples,
        "devig": devig_cases, "kelly": kelly_cases, "sequential": seq, "settle": settle,
        "clv": clv, "counts": counts, "flags": [f.value for f in QualityFlag],
        "iso": iso, "strict": strict, "feed_markets": markets, "feed_matches": matches,
        "feed_files": files, "feed_csv": csv_feed, "csv_columns": list(FEED_CSV_COLUMNS),
    }))  # fmt: skip
    print(
        f"{len(devig_cases)} devig, {len(kelly_cases)} kelly, {len(seq)} sequencial, "
        f"{len(settle)} liquidação, {len(clv)} CLV, {len(iso) + len(strict)} datas, "
        f"{len(markets)} mercados, {len(matches)} jogos, {len(files)} ficheiros JSON, "
        f"{len(csv_feed)} CSV; v2: {len(dc)} Dixon-Coles, {len(pool)} pool, {len(markets2)} "
        f"mercados, {len(matches2)} jogos, {len(files2)} ficheiros, {len(csv2)} CSV; v3: "
        f"{len(markets3)} mercados, {len(matches3)} jogos, {len(files3)} ficheiros, {len(csv3)} "
        f"CSV, {len(raw_kelly) + len(sized_kelly) + len(model_kelly)} Kelly de quartos; E3: "
        f"{len(opportunities)} feeds de oportunidades, {len(multiples)} múltiplas -> {out}"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
