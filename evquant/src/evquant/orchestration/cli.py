"""Linha de comandos do orquestrador (casca): ``python -m evquant.orchestration <comando>``.

Comandos (corre-se a partir da pasta ``evquant/``; caminhos relativos são relativos a ela):

* ``run`` — um ciclo de recolha e, se houver dados novos (ou o feed estiver velho/ausente), um
  feed novo; ``--loop`` repete a cada ``cycle_interval`` (para cron, sem ``--loop``).
* ``status`` — quotas, circuitos, o que o próximo ciclo pediria e o estado do feed (sem pedidos).
* ``feed`` — só regenera o feed a partir do cache (``--generated-at`` para um instante passado).
* ``aliases-missing`` — nomes de equipas (The Odds API e Football-Data) sem alias, com
  sugestões (``--write`` grava uma tabela nova para rever; a original nunca é alterada).

Configuração: ``--config`` (por omissão ``config/orchestrator.yaml`` se existir, senão o
exemplo). Chaves: ambiente do processo ou ``--env-file`` (por omissão ``.env`` se existir).
"""

from __future__ import annotations

import argparse
import os
import sqlite3
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, TextIO

import yaml

from evquant.core_contracts.errors import QuantError
from evquant.core_contracts.timeutils import Clock
from evquant.ingestion_cache.clock import SystemClock, sleep_seconds
from evquant.ingestion_cache.http import UrllibTransport
from evquant.ingestion_cache.ports import HttpTransport
from evquant.ingestion_cache.sqlite_store import SqliteStore
from evquant.normalization_alignment.canonical_ids import AliasConfig
from evquant.orchestration.aliases import (
    apply_suggestions,
    load_alias_config,
    missing_aliases_yaml,
    missing_team_aliases,
)
from evquant.orchestration.collector import Collector, CycleReport, summarize
from evquant.orchestration.live_feed import (
    LiveFeed,
    build_live_feed,
    gather_inputs,
    write_feed,
)
from evquant.orchestration.lock import RunLock
from evquant.orchestration.settings import (
    OrchestratorSettings,
    Secrets,
    load_orchestrator_settings_yaml,
    merged_environ,
)
from evquant.orchestration.sources import build_sources
from evquant.presentation_alerts.feed import read_feed_json

DEFAULT_CONFIG: Final = Path("config/orchestrator.yaml")
EXAMPLE_CONFIG: Final = Path("config/orchestrator.example.yaml")
DEFAULT_ENV: Final = Path(".env")


@dataclass(frozen=True, slots=True)
class Runtime:
    """Dependências da casca (substituíveis nos testes)."""

    clock: Clock
    transport: HttpTransport
    sleep: Callable[[float], None]
    environ: dict[str, str]
    out: TextIO
    err: TextIO


def default_runtime() -> Runtime:
    return Runtime(
        clock=SystemClock(),
        transport=UrllibTransport(),
        sleep=sleep_seconds,
        environ=dict(os.environ),
        out=sys.stdout,
        err=sys.stderr,
    )


def _parse_utc(text: str) -> datetime:
    value = datetime.fromisoformat(text.replace("Z", "+00:00"))
    if value.tzinfo is None:
        raise argparse.ArgumentTypeError("--generated-at precisa de fuso (ex.: ...Z)")
    return value.astimezone(UTC)


def _config_path(arg: Path | None) -> Path:
    if arg is not None:
        return arg
    return DEFAULT_CONFIG if DEFAULT_CONFIG.exists() else EXAMPLE_CONFIG


def _env_text(arg: Path | None) -> str | None:
    if arg is not None:
        return arg.read_text(encoding="utf-8-sig")
    return DEFAULT_ENV.read_text(encoding="utf-8-sig") if DEFAULT_ENV.exists() else None


def _load(args: argparse.Namespace, runtime: Runtime) -> tuple[OrchestratorSettings, Secrets]:
    settings = load_orchestrator_settings_yaml(
        _config_path(args.config).read_text(encoding="utf-8-sig")
    )
    secrets = Secrets.from_environ(merged_environ(runtime.environ, _env_text(args.env_file)))
    return settings, secrets


def _aliases(settings: OrchestratorSettings) -> AliasConfig:
    return load_alias_config(settings.aliases.read_text(encoding="utf-8-sig"))


def _key_hint(settings: OrchestratorSettings, secrets: Secrets) -> str | None:
    if secrets.the_odds_api_key is None and secrets.api_football_key is not None:
        return (
            "aviso: só API_FOOTBALL_KEY está preenchida — a chave da The Odds API vai na linha "
            "THE_ODDS_API_KEY= do .env"
        )
    return None


def _store(settings: OrchestratorSettings) -> SqliteStore:
    """Abre (e cria, na primeira vez) a base de dados; a pasta ``data/`` não vem no código."""
    settings.database.parent.mkdir(parents=True, exist_ok=True)
    return SqliteStore(settings.database)


def _lock(settings: OrchestratorSettings) -> RunLock:
    return RunLock(settings.database.with_name(settings.database.name + ".lock"))


def _fmt_ts(value: datetime | None) -> str:
    return "—" if value is None else value.astimezone(UTC).strftime("%Y-%m-%d %H:%M UTC")


def _feed_generated_at(path: Path) -> datetime | None:
    try:
        return read_feed_json(path.read_bytes()).generated_at_utc
    except (OSError, QuantError, ValueError):
        return None


def feed_due(
    settings: OrchestratorSettings, report: CycleReport | None, now: datetime
) -> tuple[bool, str]:
    """Regenera se houve dados novos, se o feed não existe/é ilegível ou se já é velho."""
    if report is not None and report.new_data:
        return True, "dados novos"
    generated = _feed_generated_at(settings.feed.json_path)
    if generated is None:
        return True, "feed ausente ou ilegível"
    if now - generated >= settings.feed.refresh_every:
        return True, f"feed de {_fmt_ts(generated)} (refresh_every)"
    return False, f"feed de {_fmt_ts(generated)} ainda atual"


def _write_report(report: CycleReport, out: TextIO) -> None:
    out.write(f"ciclo {_fmt_ts(report.started_at_utc)}\n")
    for line in report.lines:
        detail = f" — {line.detail}" if line.detail else ""
        out.write(f"  [{line.status}] {line.source}: {line.label}{detail}\n")
    plan = report.odds_plan
    if plan is not None:
        out.write(
            f"  The Odds API: usado {plan.used_before}/{plan.limit} créditos, "
            f"ritmo permite até {plan.pacing_cap}, reserva {plan.reserve}\n"
        )
        for skip in plan.skipped:
            out.write(f"    · {skip.sport_key}: {skip.reason.value}\n")
    counts = ", ".join(f"{k}={v}" for k, v in sorted(summarize(report.lines).items()))
    out.write(f"  resumo: {counts or 'nenhum pedido'}\n")
    for note in report.notes:
        out.write(f"  ! {note}\n")


def _write_feed_summary(live: LiveFeed, settings: OrchestratorSettings, out: TextIO) -> None:
    feed = live.build.feed
    out.write(
        f"feed {feed.schema_version} @ {_fmt_ts(feed.generated_at_utc)}: "
        f"{len(feed.matches)} jogos, {sum(len(m.markets) for m in feed.matches)} mercados, "
        f"{len(live.build.skipped)} linhas ignoradas → {settings.feed.json_path}\n"
    )
    if live.aliases.provisional:
        out.write(
            f"  {len(live.aliases.provisional)} equipas com id provisório (só mercado, sem "
            "modelo): corre 'aliases-missing'\n"
        )
    if live.availability:
        out.write(f"  {live.availability} registos de ausências/onzes no contexto\n")
    for note in live.inputs.notes:
        out.write(f"  ! {note}\n")


def _make_feed(
    store: SqliteStore,
    settings: OrchestratorSettings,
    secrets: Secrets,
    generated_at: datetime,
    out: TextIO,
) -> LiveFeed:
    live = build_live_feed(
        store, settings, build_sources(settings, secrets), _aliases(settings), generated_at
    )
    write_feed(live.build, settings.feed.json_path, settings.feed.csv_path)
    _write_feed_summary(live, settings, out)
    return live


# --------------------------------------------------------------------------- comandos


def cmd_run(args: argparse.Namespace, runtime: Runtime) -> int:
    settings, secrets = _load(args, runtime)
    out = runtime.out
    if secrets.the_odds_api_key is None:
        out.write("aviso: THE_ODDS_API_KEY ausente — só CSV gratuitos e leitura do cache\n")
        hint = _key_hint(settings, secrets)
        if hint is not None:
            out.write(hint + "\n")
    cycles = 0
    with _lock(settings), _store(settings) as store:
        collector = Collector(
            settings=settings,
            secrets=secrets,
            store=store,
            transport=runtime.transport,
            clock=runtime.clock,
            sleep=runtime.sleep,
        )
        while True:
            try:
                report = collector.run_cycle()
                _write_report(report, out)
                if not args.no_feed:
                    now = runtime.clock.now_utc()
                    due, why = feed_due(settings, report, now)
                    if due:
                        out.write(f"feed: a regenerar ({why})\n")
                        _make_feed(store, settings, secrets, now, out)
                    else:
                        out.write(f"feed: {why}\n")
            except QuantError as exc:
                if not args.loop:
                    raise
                runtime.err.write(f"erro no ciclo (continua no próximo): {exc}\n")
            out.flush()
            cycles += 1
            if not args.loop or (args.max_cycles is not None and cycles >= args.max_cycles):
                return 0
            runtime.sleep(settings.cycle_interval.total_seconds())


def cmd_status(args: argparse.Namespace, runtime: Runtime) -> int:
    settings, secrets = _load(args, runtime)
    out = runtime.out
    out.write(
        f"chaves: THE_ODDS_API_KEY={'definida' if secrets.the_odds_api_key else 'ausente'}, "
        f"API_FOOTBALL_KEY={'definida' if secrets.api_football_key else 'ausente'}\n"
    )
    hint = _key_hint(settings, secrets)
    if hint is not None:
        out.write(hint + "\n")
    with _store(settings) as store:
        collector = Collector(
            settings=settings,
            secrets=secrets,
            store=store,
            transport=runtime.transport,
            clock=runtime.clock,
            sleep=runtime.sleep,
        )
        preview = collector.preview()
        breakers = collector.breaker_states()
    out.write(f"agora {_fmt_ts(preview.now_utc)}\n")
    for source, decision in sorted(preview.quotas.items()):
        out.write(
            f"  quota {source}: usado {decision.used}/{decision.limit}, "
            f"restam {decision.remaining}; circuito {breakers.get(source, '—')}\n"
        )
    plan = preview.odds_plan
    if plan is not None:
        out.write(
            f"próximo ciclo The Odds API (ritmo até {plan.pacing_cap}, reserva {plan.reserve}):\n"
        )
        for planned in plan.selected:
            out.write(
                f"  pediria {planned.sport_key} [{planned.band.name}, {planned.cost} créd.]\n"
            )
        for skip in plan.skipped:
            out.write(f"  salta {skip.sport_key}: {skip.reason.value}\n")
    out.write(f"próximo ciclo, outras fontes: {len(preview.job_plan.selected)} pedidos\n")
    for job in preview.job_plan.selected:
        out.write(f"  pediria {job.source}: {job.label}\n")
    for note in preview.notes:
        out.write(f"  ! {note}\n")
    generated = _feed_generated_at(settings.feed.json_path)
    out.write(f"feed {settings.feed.json_path}: {_fmt_ts(generated)}\n")
    return 0


def cmd_feed(args: argparse.Namespace, runtime: Runtime) -> int:
    settings, secrets = _load(args, runtime)
    generated_at = args.generated_at or runtime.clock.now_utc()
    with _lock(settings), _store(settings) as store:
        _make_feed(store, settings, secrets, generated_at, runtime.out)
    return 0


def cmd_aliases_missing(args: argparse.Namespace, runtime: Runtime) -> int:
    settings, secrets = _load(args, runtime)
    config = _aliases(settings)
    now = runtime.clock.now_utc()
    with _store(settings) as store:
        inputs = gather_inputs(store, settings, build_sources(settings, secrets), now)
    seen = (*inputs.batch.fixtures, *inputs.odds_fixtures)
    missing = missing_team_aliases(config, seen)
    out = runtime.out
    if not missing:
        out.write("todas as equipas vistas (The Odds API e Football-Data) têm alias\n")
        return 0
    for item in missing:
        if item.suggestion is not None:
            hint = f"sugestão {item.suggestion}"
        elif item.candidates:
            hint = f"ambíguo: {', '.join(item.candidates)}"
        else:
            hint = "sem sugestão (cria o id à mão)"
        out.write(f"  {item.source} [{item.competition_alias}] {item.alias!r}: {hint}\n")
    snippet = missing_aliases_yaml(missing)
    if snippet:
        out.write("\nexcerto para rever (só sugestões únicas):\n" + snippet)
    if args.write is not None:
        if args.write.resolve() == settings.aliases.resolve():
            raise QuantError("--write não pode ser a tabela em uso: grava noutro ficheiro e revê")
        merged = apply_suggestions(config, missing)
        args.write.parent.mkdir(parents=True, exist_ok=True)
        args.write.write_text(
            yaml.safe_dump(merged.model_dump(mode="json"), allow_unicode=True, sort_keys=True),
            encoding="utf-8",
        )
        out.write(f"\ntabela com sugestões gravada em {args.write} (revê antes de usar)\n")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m evquant.orchestration",
        description="Orquestrador de recolha (plano gratuito) e feed da Mesa",
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--config", type=Path, help="YAML do orquestrador")
    common.add_argument("--env-file", type=Path, help="ficheiro .env com as chaves")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", parents=[common], help="ciclo de recolha + feed")
    run.add_argument("--loop", action="store_true", help="repete a cada cycle_interval")
    run.add_argument("--max-cycles", type=int, help="com --loop: pára ao fim de N ciclos")
    run.add_argument("--no-feed", action="store_true", help="só recolhe, não gera o feed")
    run.set_defaults(handler=cmd_run)
    status = sub.add_parser("status", parents=[common], help="quotas e próximo ciclo")
    status.set_defaults(handler=cmd_status)
    feed = sub.add_parser("feed", parents=[common], help="regenera o feed a partir do cache")
    feed.add_argument("--generated-at", type=_parse_utc, help="instante de decisão (UTC)")
    feed.set_defaults(handler=cmd_feed)
    missing = sub.add_parser(
        "aliases-missing", parents=[common], help="equipas sem alias (com sugestões)"
    )
    missing.add_argument("--write", type=Path, help="grava tabela + sugestões neste ficheiro")
    missing.set_defaults(handler=cmd_aliases_missing)
    return parser


def main(argv: Sequence[str] | None = None, runtime: Runtime | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if getattr(args, "max_cycles", None) is not None and args.max_cycles < 1:
        parser.error("--max-cycles tem de ser >= 1")
    rt = runtime or default_runtime()
    handler: Callable[[argparse.Namespace, Runtime], int] = args.handler
    try:
        return handler(args, rt)
    except KeyboardInterrupt:
        rt.err.write("interrompido\n")
        return 130
    except (QuantError, OSError, ValueError, sqlite3.Error) as exc:
        rt.err.write(f"erro: {exc}\n")
        return 2


__all__ = ["Runtime", "build_parser", "default_runtime", "feed_due", "main"]
