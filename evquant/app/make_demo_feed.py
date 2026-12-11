"""Gera o feed de demonstração ``mesa-feed/3`` (dados SINTÉTICOS, ``synthetic = true``).

Uso: ``PYTHONPATH=src python3 app/make_demo_feed.py app/examples/mesa-feed-demo-sintetico``
(escreve ``.json`` e ``.csv``). Determinístico: ``np.random.default_rng`` com seed fixa e
nenhuma leitura de relógio (todos os instantes derivam de :data:`GENERATED_AT`).

Tudo é inventado (liga, equipas, estádios, jogadores e casas ``sharp_a``/``sharp_b``/``soft_a``/
``soft_b``) para mostrar na Mesa o que o exemplo real não tem: contexto completo (descanso,
densidade, viagem, ausências ponderadas por minutos e contribuição ofensiva, onze confirmado),
sinais de Steam e de RLM e o Kelly sobre a distribuição Dixon-Coles nas linhas de quarto. Os
dados atravessam o pipeline de produção (registos de fonte → normalização → contexto → modelo →
movimentos → contrato), por isso um feed sintético tem as mesmas garantias anti-leakage: inclui
um registo de lesão publicado depois de ``generated_at`` que tem de ficar de fora. A Mesa não
deixa registar apostas a partir de um feed sintético.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np

from evquant.core_contracts.schemas import (
    AvailabilityStatus,
    ContextKind,
    MarketKey,
    MarketKind,
    MatchResult,
    SourceContextRecord,
    SourceFixtureRecord,
    SourceOddsRecord,
    SourcePlayerStatsRecord,
    SourceResultRecord,
)
from evquant.ingestion_cache.ports import HistoryBatch
from evquant.modeling_calibration.context import ContextConfig
from evquant.modeling_calibration.dixon_coles import market_probabilities, score_matrix
from evquant.modeling_calibration.market_moves import MovesConfig
from evquant.normalization_alignment.canonical_ids import (
    AliasTable,
    normalize_availability,
    normalize_fixture,
    normalize_player_stats,
)
from evquant.presentation_alerts.feed import (
    ContextData,
    ContextSettings,
    GeneratorConfig,
    ModelSettings,
    feed_to_csv,
    feed_to_json,
    generate_feed_from_history,
)

SEED: Final = 20_261_211
SOURCE: Final = "demo"
GENERATED_AT: Final = datetime(2026, 1, 7, 19, 0, tzinfo=UTC)
LEAGUE: Final = "demo.liga_sintetica"
CUP: Final = "demo.taca_sintetica"
SNAPSHOT_STEP: Final = timedelta(minutes=20)
SNAPSHOTS: Final = 72  # 24 h de série pré-jogo por casa
BOOKS: Final = {"sharp_a": 0.025, "sharp_b": 0.03, "soft_a": 0.06, "soft_b": 0.065}  # margem

# (id canónico, nome, (lat, lon) do estádio fictício, ataque, defesa)
TEAMS: Final = (
    ("demo.vale_verde", "Vale Verde", (41.15, -8.61), 0.30, -0.20),
    ("demo.serra_alta", "Serra Alta", (40.20, -8.42), 0.22, -0.10),
    ("demo.costa_sul", "Costa Sul", (37.02, -7.93), 0.10, 0.05),
    ("demo.ribeira", "Ribeira", (41.55, -8.43), 0.05, -0.05),
    ("demo.monte_claro", "Monte Claro", (38.57, -7.91), 0.00, 0.00),
    ("demo.lago_azul", "Lago Azul", (39.74, -8.81), -0.02, 0.08),
    ("demo.planicie", "Planície", (38.02, -7.86), -0.08, 0.02),
    ("demo.torre_velha", "Torre Velha", (40.66, -7.91), -0.10, 0.10),
    ("demo.ponte_nova", "Ponte Nova", (41.80, -6.76), -0.15, 0.05),
    ("demo.campo_largo", "Campo Largo", (39.29, -7.43), -0.18, 0.12),
    ("demo.porto_seco", "Porto Seco", (37.14, -8.54), -0.20, 0.15),
    ("demo.alto_mar", "Alto Mar", (32.65, -16.91), -0.12, 0.08),
)
HOME_ADVANTAGE: Final = 0.25
BASE_RATE: Final = math.log(1.30)
SQUAD: Final = 16  # 11 habituais + 5 suplentes


@dataclass(frozen=True, slots=True)
class Player:
    alias: str
    name: str
    team: int
    usual_minutes: float  # minutos habituais quando é convocado
    attack_rate: float  # remates + passes para remate por 90 min


@dataclass(frozen=True, slots=True)
class Upcoming:
    home: int
    away: int
    kickoff: datetime
    quarter_line: float  # linha AH x.25/x.75 do mercado de handicap


def _fixture(home: int, away: int, kickoff: datetime, competition: str) -> SourceFixtureRecord:
    return SourceFixtureRecord(
        source=SOURCE,
        competition_alias=competition,
        home_alias=TEAMS[home][1],
        away_alias=TEAMS[away][1],
        kickoff_utc=kickoff,
    )


def aliases() -> AliasTable:
    return AliasTable.from_mapping(
        {
            "version": "demo-2026-01",
            "competitions": {
                LEAGUE: {SOURCE: ["Liga Sintética"]},
                CUP: {SOURCE: ["Taça Sintética"]},
            },
            "teams": {cid: {SOURCE: [name]} for cid, name, *_ in TEAMS},
            "books": {book: {SOURCE: [book]} for book in BOOKS},
        }
    )


def _round_robin(n: int) -> list[list[tuple[int, int]]]:
    """Método do círculo: n − 1 jornadas de ida (casa/fora alternados) e a volta espelhada."""
    teams = list(range(n))
    first: list[list[tuple[int, int]]] = []
    for r in range(n - 1):
        pairs = [(teams[i], teams[n - 1 - i]) for i in range(n // 2)]
        first.append([(a, b) if (r + i) % 2 == 0 else (b, a) for i, (a, b) in enumerate(pairs)])
        teams = [teams[0], teams[-1], *teams[1:-1]]
    return first + [[(b, a) for a, b in rnd] for rnd in first]


def _round_kickoffs(index: int, pairs: list[tuple[int, int]]) -> list[datetime]:
    """Jornadas semanais ao sábado; antes do feed o calendário aperta (24/12, 27/12 e 3–5/1):
    quem joga à segunda-feira chega ao jogo de quarta com menos de 72 h de descanso."""
    saturday = datetime(2025, 8, 16, 15, 0, tzinfo=UTC) + timedelta(weeks=index)
    special = {
        18: datetime(2025, 12, 24, 20, 0, tzinfo=UTC),
        19: datetime(2025, 12, 27, 15, 0, tzinfo=UTC),
        20: datetime(2026, 1, 3, 15, 0, tzinfo=UTC),
    }
    start = special.get(index, saturday)
    if index == 20:
        monday = {0, 2, 5, 11}  # equipas dos dois primeiros jogos do feed
        return [
            start + timedelta(days=2, hours=5) if {h, a} & monday else start + timedelta(days=i % 2)
            for i, (h, a) in enumerate(pairs)
        ]
    return [start + timedelta(hours=2 * (i % 2)) for i in range(len(pairs))]


def _rates(home: int, away: int) -> tuple[float, float]:
    lam = math.exp(BASE_RATE + HOME_ADVANTAGE + TEAMS[home][3] + TEAMS[away][4])
    mu = math.exp(BASE_RATE + TEAMS[away][3] + TEAMS[home][4])
    return lam, mu


def _odds(probabilities: tuple[float, ...], margin: float) -> tuple[float, ...]:
    return tuple(round(1.0 / (p * (1.0 + margin)), 3) for p in probabilities)


def squads(rng: np.random.Generator) -> list[Player]:
    players: list[Player] = []
    for t, (_cid, name, *_rest) in enumerate(TEAMS):
        for k in range(SQUAD):
            starter = k < 11
            forward = k in (8, 9, 10)
            midfielder = k in (5, 6, 7)
            rate = 2.6 if forward else 1.4 if midfielder else 0.35 if k else 0.02
            players.append(
                Player(
                    alias=f"{t:02d}{k:02d}",
                    name=f"{name} #{k + 1}",
                    team=t,
                    usual_minutes=float(rng.uniform(78, 90) if starter else rng.uniform(12, 30)),
                    attack_rate=float(rate * rng.uniform(0.7, 1.3) if starter else rate * 0.6),
                )
            )
    return players


def history(rng: np.random.Generator, players: list[Player]) -> tuple[
    list[SourceFixtureRecord], list[SourceOddsRecord], list[SourceResultRecord],
    list[SourcePlayerStatsRecord],
]:  # fmt: skip
    """21 jornadas jogadas (126 jogos) com odds sharp pré-jogo, resultados e estatísticas."""
    fixtures: list[SourceFixtureRecord] = []
    odds: list[SourceOddsRecord] = []
    results: list[SourceResultRecord] = []
    stats: list[SourcePlayerStatsRecord] = []
    rounds = _round_robin(len(TEAMS))
    one_x_two = MarketKey(kind=MarketKind.ONE_X_TWO)
    for index, pairs in enumerate(rounds[:21]):
        for (home, away), kickoff in zip(pairs, _round_kickoffs(index, pairs), strict=True):
            fixture = _fixture(home, away, kickoff, "Liga Sintética")
            fixtures.append(fixture)
            lam, mu = _rates(home, away)
            matrix = score_matrix(lam, mu, -0.08, max_goals=12)
            fair = market_probabilities(matrix, one_x_two).probabilities
            noisy = np.asarray(fair) * rng.lognormal(0.0, 0.04, 3)
            quoted = tuple(float(p) for p in noisy / noisy.sum())
            seen = kickoff - timedelta(hours=1)
            odds.append(
                SourceOddsRecord(
                    fixture=fixture, market=one_x_two, book_alias="sharp_a",
                    odds=_odds(quoted, BOOKS["sharp_a"]), source_ts_utc=seen,
                    fetched_at_utc=seen, effective_ts_utc=seen,
                )
            )  # fmt: skip
            goals = (int(rng.poisson(lam)), int(rng.poisson(mu)))
            final = kickoff + timedelta(hours=2)
            results.append(
                SourceResultRecord(
                    fixture=fixture, home_goals=goals[0], away_goals=goals[1],
                    fetched_at_utc=final, effective_ts_utc=final,
                )
            )  # fmt: skip
            posted = kickoff + timedelta(hours=3)
            for p in players:
                if p.team not in (home, away):
                    continue
                played = p.usual_minutes >= 60 or rng.random() < 0.7
                minutes = (
                    int(min(90, max(1, round(rng.normal(p.usual_minutes, 6))))) if played else None
                )
                involvement = (
                    int(rng.poisson(p.attack_rate * minutes / 90)) if minutes is not None else 0
                )
                key_passes = int(rng.binomial(involvement, 0.4))
                stats.append(
                    SourcePlayerStatsRecord(
                        fixture=fixture, team_alias=TEAMS[p.team][1], player_alias=p.alias,
                        player_name=p.name, minutes=minutes,
                        shots_total=None if minutes is None else involvement - key_passes,
                        key_passes=None if minutes is None else key_passes,
                        fetched_at_utc=posted, effective_ts_utc=posted,
                    )
                )  # fmt: skip
    return fixtures, odds, results, stats


def cup_schedule(table: AliasTable) -> list[MatchResult]:
    """Jogos da taça a meio da semana (só para descanso e densidade: all_competitions)."""
    out: list[MatchResult] = []
    for home, away, kickoff in (
        (0, 7, datetime(2025, 12, 30, 19, 45, tzinfo=UTC)),
        (2, 11, datetime(2025, 12, 31, 18, 0, tzinfo=UTC)),
        (4, 9, datetime(2025, 12, 31, 20, 30, tzinfo=UTC)),
    ):
        fixture = normalize_fixture(table, _fixture(home, away, kickoff, "Taça Sintética"))
        out.append(
            MatchResult(
                match_id=fixture.match_id, competition_id=fixture.competition_id,
                home_team_id=fixture.home_team_id, away_team_id=fixture.away_team_id,
                kickoff_utc=kickoff, home_goals=1, away_goals=0,
                effective_ts_utc=kickoff + timedelta(hours=2),
            )
        )  # fmt: skip
    return out


UPCOMING: Final = (
    Upcoming(0, 11, datetime(2026, 1, 7, 19, 30, tzinfo=UTC), -0.75),  # onze confirmado; steam fora
    Upcoming(2, 5, datetime(2026, 1, 7, 20, 15, tzinfo=UTC), -0.25),
    Upcoming(4, 1, datetime(2026, 1, 8, 19, 45, tzinfo=UTC), 0.25),  # RLM no OU 2.5
    Upcoming(6, 3, datetime(2026, 1, 8, 20, 0, tzinfo=UTC), 0.25),
    Upcoming(8, 7, datetime(2026, 1, 9, 19, 30, tzinfo=UTC), -0.25),  # steam AH casa
    Upcoming(10, 9, datetime(2026, 1, 10, 15, 0, tzinfo=UTC), 0.75),
)


def _drift(steps: int, start: int, end: int, total: float) -> np.ndarray:
    """Deslocamento acumulado: 0 antes de ``start``, rampa linear até ``total`` em ``end``."""
    out = np.zeros(steps)
    for k in range(steps):
        if k >= end:
            out[k] = total
        elif k > start:
            out[k] = total * (k - start) / (end - start)
    return out


def upcoming_odds(
    rng: np.random.Generator,
) -> tuple[list[SourceFixtureRecord], list[SourceOddsRecord]]:
    """Séries de 24 h (de 20 em 20 min) por casa; probabilidades justas com ruído pequeno e
    três movimentos injetados (steam 1X2, RLM OU, steam AH)."""
    fixtures: list[SourceFixtureRecord] = []
    odds: list[SourceOddsRecord] = []
    last = GENERATED_AT - timedelta(minutes=10)
    times = [last - SNAPSHOT_STEP * (SNAPSHOTS - 1 - k) for k in range(SNAPSHOTS)]
    for number, game in enumerate(UPCOMING):
        fixture = _fixture(game.home, game.away, game.kickoff, "Liga Sintética")
        fixtures.append(fixture)
        lam, mu = _rates(game.home, game.away)
        matrix = score_matrix(lam, mu, -0.08, max_goals=12)
        markets = (
            MarketKey(kind=MarketKind.ONE_X_TWO),
            MarketKey(kind=MarketKind.OVER_UNDER, line=2.5),
            MarketKey(kind=MarketKind.ASIAN_HANDICAP, line=game.quarter_line),
        )
        for market in markets:
            base = np.asarray(market_probabilities(matrix, market).probabilities)
            size = len(base)
            for book, margin in BOOKS.items():
                sharp = book.startswith("sharp")
                shift = np.zeros((SNAPSHOTS, size))
                if number == 0 and market.kind is MarketKind.ONE_X_TWO and sharp:
                    move = _drift(SNAPSHOTS, 60, 62, 0.035)  # +3,5 p.p. fora em 40 min
                    shift[:, 2] += move
                    shift[:, 0] -= move
                if number == 2 and market.kind is MarketKind.OVER_UNDER:
                    move = _drift(SNAPSHOTS, 20, 56, 0.025 if sharp else -0.025)
                    shift[:, 0] += move
                    shift[:, 1] -= move
                if number == 4 and market.kind is MarketKind.ASIAN_HANDICAP and sharp:
                    # +5 p.p. casa em 40 min só nas sharp: as soft ficam para trás e a linha de
                    # quarto passa a ter valor nelas (Kelly sobre a distribuição na Mesa).
                    move = _drift(SNAPSHOTS, 50, 52, 0.05)
                    shift[:, 0] += move
                    shift[:, 1] -= move
                noise = rng.normal(0.0, 0.0012, (SNAPSHOTS, size)).cumsum(axis=0) * 0.5
                for k, ts in enumerate(times):
                    p = np.clip(base + shift[k] + noise[k] - noise[k].mean(), 0.02, 0.98)
                    probabilities = tuple(float(v) for v in p / p.sum())
                    fetched = ts + timedelta(seconds=5)
                    odds.append(
                        SourceOddsRecord(
                            fixture=fixture, market=market, book_alias=book,
                            odds=_odds(probabilities, margin), source_ts_utc=ts,
                            fetched_at_utc=fetched, effective_ts_utc=fetched,
                        )
                    )  # fmt: skip
    return fixtures, odds


def availability(players: list[Player]) -> list[SourceContextRecord]:
    """Lesões, castigos, dúvidas e o onze do 1.º jogo; e uma lesão publicada DEPOIS de
    ``generated_at`` (look-ahead) que o contexto tem de ignorar."""
    by_team = {t: [p for p in players if p.team == t] for t in range(len(TEAMS))}
    records: list[SourceContextRecord] = []

    def add(game: Upcoming, team: int, player: Player, kind: ContextKind,
            status: AvailabilityStatus, at: datetime) -> None:  # fmt: skip
        records.append(
            SourceContextRecord(
                fixture=_fixture(game.home, game.away, game.kickoff, "Liga Sintética"),
                kind=kind, team_alias=TEAMS[team][1], player_alias=player.alias,
                player_name=player.name, status=status, source_ts_utc=at,
                fetched_at_utc=at, effective_ts_utc=at,
            )
        )  # fmt: skip

    first = UPCOMING[0]
    lineup_at = first.kickoff - timedelta(minutes=35)
    for team in (first.home, first.away):
        squad = by_team[team]
        starters = [p for p in squad if p.alias[2:] != "09"][:11]  # #10 fica de fora
        for p in squad:
            if p in starters:
                add(first, team, p, ContextKind.LINEUP, AvailabilityStatus.STARTING, lineup_at)
            elif p.alias[2:] != "09":
                add(first, team, p, ContextKind.LINEUP, AvailabilityStatus.BENCH, lineup_at)
    earlier = GENERATED_AT - timedelta(days=1)
    second, third, fourth = UPCOMING[1], UPCOMING[2], UPCOMING[3]
    add(
        second,
        second.away,
        by_team[second.away][9],
        ContextKind.INJURY,
        AvailabilityStatus.OUT,
        earlier,
    )
    add(
        second,
        second.away,
        by_team[second.away][8],
        ContextKind.INJURY,
        AvailabilityStatus.OUT,
        earlier,
    )
    add(
        second,
        second.away,
        by_team[second.away][6],
        ContextKind.INJURY,
        AvailabilityStatus.DOUBTFUL,
        earlier,
    )
    add(
        third,
        third.home,
        by_team[third.home][10],
        ContextKind.SUSPENSION,
        AvailabilityStatus.OUT,
        earlier,
    )
    add(
        fourth,
        fourth.home,
        by_team[fourth.home][2],
        ContextKind.INJURY,
        AvailabilityStatus.OUT,
        earlier,
    )
    # Publicada 30 min depois do feed: fora do contexto (effective_ts > t_decision).
    add(third, third.away, by_team[third.away][9], ContextKind.INJURY, AvailabilityStatus.OUT,
        GENERATED_AT + timedelta(minutes=30))  # fmt: skip
    return records


def build() -> tuple[str, str]:
    rng = np.random.default_rng(SEED)
    table = aliases()
    players = squads(rng)
    past, past_odds, results, stats = history(rng, players)
    next_fixtures, next_odds = upcoming_odds(rng)
    batch = HistoryBatch(
        fixtures=(*past, *next_fixtures),
        odds=(*past_odds, *next_odds),
        closing=(),
        results=tuple(results),
    )
    player_stats = tuple(
        s for s in (normalize_player_stats(table, r) for r in stats) if s is not None
    )
    data = ContextData(
        venues={cid: coords for cid, _name, coords, *_ in TEAMS},
        availability=tuple(normalize_availability(table, r) for r in availability(players)),
        player_stats=player_stats,
        schedule=tuple(cup_schedule(table)),
    )
    config = GeneratorConfig(
        sharp_book="sharp_a",
        target_books=("soft_a", "soft_b"),
        model_version="demo-sintetico/1",
        model=ModelSettings(),
        context=ContextSettings(
            context=ContextConfig(),
            moves=MovesConfig(sharp_books=("sharp_a", "sharp_b")),
            all_competitions=True,
        ),
        synthetic=True,
    )
    build = generate_feed_from_history(
        batch, table, generated_at_utc=GENERATED_AT, config=config, context_data=data
    )
    if build.skipped:
        raise SystemExit(f"o feed de demonstração não pode recusar nada: {build.skipped[:3]}")
    return feed_to_json(build.feed) + "\n", feed_to_csv(build.feed)


def main(stem: Path) -> None:
    text, table = build()
    stem.with_suffix(".json").write_text(text, encoding="utf-8")
    stem.with_suffix(".csv").write_text(table, encoding="utf-8")
    print(f"{stem}.json/.csv ({len(text)} + {len(table)} bytes)")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
