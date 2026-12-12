"""Linha de comandos do orquestrador (casca): ``python -m evquant.orchestration <comando>``.

Comandos (corre-se a partir da pasta ``evquant/``; caminhos relativos são relativos a ela):

* ``run`` — um ciclo de recolha e, se houver dados novos (ou o feed estiver velho/ausente), um
  feed novo; ``--loop`` repete a cada ``cycle_interval`` (para cron, sem ``--loop``).
* ``status`` — quotas, circuitos, o que o próximo ciclo pediria e o estado do feed (sem pedidos).
* ``feed`` — só regenera o feed a partir do cache (``--generated-at`` para um instante passado).
* ``set-key NOME`` — pede a chave sem a mostrar (``getpass``) e grava/atualiza ``NOME=`` no
  ``.env``; a chave nunca passa pelo browser nem pela API (a Mesa só vê «configurada/em falta»).
* ``aliases-missing`` — nomes de equipas (The Odds API e Football-Data) sem alias, com
  sugestões (``--write`` grava uma tabela nova para rever; a original nunca é alterada).

Configuração: ``--config`` (por omissão ``config/orchestrator.yaml`` se existir, senão o
exemplo). Chaves: ambiente do processo ou ``--env-file`` (por omissão ``.env`` se existir).

``run`` e ``status`` gravam ``mesa-status.json`` (contrato ``mesa-status/1``) ao lado do feed:
quotas, circuitos, último ciclo, equipas sem alias e se cada chave está configurada — nunca o
valor. A API serve-o em ``GET /v1/status`` (``--status``).
"""

from __future__ import annotations

import argparse
import getpass
import os
import re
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
from evquant.orchestration.collector import Collector, CycleReport, Preview, summarize
from evquant.orchestration.live_feed import (
    LiveFeed,
    build_live_feed,
    gather_inputs,
    write_feed,
    write_text_atomic,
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
from evquant.presentation_alerts.status import (
    KeyStatus,
    MesaStatus,
    QuotaStatus,
    read_status_json,
    status_to_json,
)

DEFAULT_CONFIG: Final = Path("config/orchestrator.yaml")
EXAMPLE_CONFIG: Final = Path("config/orchestrator.example.yaml")
DEFAULT_ENV: Final = Path(".env")
STATUS_NAME: Final = "mesa-status.json"
SECRET_NAMES: Final = ("THE_ODDS_API_KEY", "API_FOOTBALL_KEY")
_KEY_VALUE: Final = re.compile(r"^[A-Za-z0-9_.:+/=-]{8,256}$")


@dataclass(frozen=True, slots=True)
class Runtime:
    """Dependências da casca (substituíveis nos testes)."""

    clock: Clock
    transport: HttpTransport
    sleep: Callable[[float], None]
    environ: dict[str, str]
    out: TextIO
    err: TextIO
    read_secret: Callable[[str], str] = getpass.getpass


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


def status_path(settings: OrchestratorSettings) -> Path:
    return settings.feed.json_path.with_name(STATUS_NAME)


def _previous_status(path: Path) -> MesaStatus | None:
    try:
        return read_status_json(path.read_bytes())
    except (OSError, QuantError):
        return None


def build_status(
    settings: OrchestratorSettings,
    secrets: Secrets,
    preview: Preview,
    breakers: dict[str, str],
    report: CycleReport | None,
    live: LiveFeed | None,
) -> MesaStatus:
    """Estado para a Mesa; o que este comando não sabe vem do ``mesa-status.json`` anterior."""
    previous = _previous_status(status_path(settings))
    quotas = settings.ingestion.quotas()
    feed_at = feed_matches = feed_synthetic = None
    try:
        feed = read_feed_json(settings.feed.json_path.read_bytes())
    except (OSError, QuantError, ValueError):
        feed = None
    if feed is not None:
        feed_at, feed_matches, feed_synthetic = (
            feed.generated_at_utc,
            len(feed.matches),
            feed.synthetic,
        )
    if live is not None:
        provisional = tuple(sorted(live.aliases.provisional))
    else:
        provisional = previous.provisional_teams if previous is not None else ()
    last_cycle: datetime | None
    if report is not None:
        last_cycle, counts = report.started_at_utc, summarize(report.lines)
    elif previous is not None:
        last_cycle, counts = previous.last_cycle_utc, dict(previous.cycle_counts)
    else:
        last_cycle, counts = None, {}
    plan = preview.odds_plan
    notes = (*preview.notes, *(report.notes if report is not None else ()))
    return MesaStatus(
        generated_at_utc=preview.now_utc,
        keys=(
            KeyStatus(
                name="THE_ODDS_API_KEY",
                configured=secrets.the_odds_api_key is not None,
                required=True,
            ),
            KeyStatus(
                name="API_FOOTBALL_KEY",
                configured=secrets.api_football_key is not None,
                required=False,
            ),
        ),
        quotas=tuple(
            QuotaStatus(
                source=source,
                used=decision.used,
                limit=decision.limit,
                remaining=decision.remaining,
                period=quotas[source].period.value,
                circuit=breakers.get(source),
            )
            for source, decision in sorted(preview.quotas.items())
        ),
        last_cycle_utc=last_cycle,
        cycle_counts=counts,
        next_odds_requests=len(plan.selected) if plan is not None else 0,
        next_odds_credits=sum(x.cost for x in plan.selected) if plan is not None else 0,
        feed_generated_at_utc=feed_at,
        feed_matches=feed_matches,
        feed_synthetic=feed_synthetic,
        provisional_teams=provisional,
        notes=tuple(dict.fromkeys(notes)),
    )


def _save_status(
    settings: OrchestratorSettings,
    secrets: Secrets,
    collector: Collector,
    report: CycleReport | None,
    live: LiveFeed | None,
) -> None:
    status = build_status(
        settings, secrets, collector.preview(), collector.breaker_states(), report, live
    )
    write_text_atomic(status_path(settings), status_to_json(status) + "\n")


def set_env_value(text: str, name: str, value: str) -> str:
    """Substitui (ou acrescenta) ``NOME=valor`` mantendo as outras linhas e comentários."""
    out: list[str] = []
    done = False
    for line in text.splitlines():
        stripped = line.strip()
        if re.match(rf"^(?:export\s+)?{re.escape(name)}\s*=", stripped):
            if not done:
                out.append(f"{name}={value}")
                done = True
            continue
        out.append(line)
    if not done:
        out.append(f"{name}={value}")
    return "\n".join(out) + "\n"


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
                live = None
                if not args.no_feed:
                    now = runtime.clock.now_utc()
                    due, why = feed_due(settings, report, now)
                    if due:
                        out.write(f"feed: a regenerar ({why})\n")
                        live = _make_feed(store, settings, secrets, now, out)
                    else:
                        out.write(f"feed: {why}\n")
                _save_status(settings, secrets, collector, report, live)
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
        status = build_status(settings, secrets, preview, breakers, None, None)
    write_text_atomic(status_path(settings), status_to_json(status) + "\n")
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
    if status.provisional_teams:
        out.write(
            f"{len(status.provisional_teams)} equipas sem alias (só mercado): corre "
            "'aliases-missing'\n"
        )
    out.write(f"estado para a Mesa: {status_path(settings)}\n")
    return 0


def cmd_set_key(args: argparse.Namespace, runtime: Runtime) -> int:
    """Grava a chave no ``.env`` sem a mostrar nem a pôr no histórico do terminal."""
    name: str = args.name
    path: Path = args.env_file or DEFAULT_ENV
    value = runtime.read_secret(f"Cola a chave {name} (não aparece no ecrã) e carrega Enter: ")
    value = value.strip()
    if not _KEY_VALUE.match(value):
        raise QuantError(
            f"{name}: a chave tem de ter 8–256 caracteres sem espaços nem aspas — nada gravado"
        )
    text = path.read_text(encoding="utf-8-sig") if path.exists() else ""
    write_text_atomic(path, set_env_value(text, name, value))
    runtime.out.write(
        f"{name} gravada em {path} ({len(value)} caracteres). Não a partilhes; se a colaste "
        "noutro sítio, gera uma nova no painel da fonte.\n"
    )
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
    set_key = sub.add_parser("set-key", help="grava uma chave no .env sem a mostrar")
    set_key.add_argument("name", choices=SECRET_NAMES)
    set_key.add_argument("--env-file", type=Path, help="ficheiro .env (por omissão .env)")
    set_key.set_defaults(handler=cmd_set_key)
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


__all__ = [
    "Runtime",
    "build_parser",
    "build_status",
    "default_runtime",
    "feed_due",
    "main",
    "set_env_value",
    "status_path",
]
