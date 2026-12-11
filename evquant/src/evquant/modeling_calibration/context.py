"""Contexto de um jogo em ``t_decision`` (núcleo puro): fadiga, viagem e ausências.

Saída: :class:`~evquant.core_contracts.schemas.MatchContext`, com multiplicadores de ataque e de
defesa por equipa que ajustam os golos esperados do Dixon-Coles::

    λ = λ_base · casa.ataque · fora.defesa        μ = μ_base · fora.ataque · casa.defesa

Fadiga ``F`` por equipa (limitada a ``fatigue_cap``):

* recuperação: ``rest_penalty_per_hour · max(0, rest_reference_hours − horas desde o kickoff do
  jogo anterior)`` (72 h por omissão);
* densidade: ``density_penalty_per_match · max(0, jogos nos últimos window_days −
  density_baseline)``;
* viagem (só a equipa de fora): ``min(travel_penalty_cap, travel_penalty_per_1000km · km/1000)``,
  com ``km`` a distância de círculo máximo entre os estádios (haversine, R = 6371,0088 km).

Ausências: partilhas ponderadas pelos minutos jogados e pelo envolvimento ofensivo (remates +
passes para remate) nos jogos anteriores, com decaimento exponencial (meia-vida
``stats_half_life_days``). Disponibilidade de cada jogador neste jogo:

* onze confirmado: titular 1; suplente ``min(1, bench_expected_minutes / minutos médios
  quando joga)`` (um suplente habitual não "falta"); fora da convocatória 0;
* sem onze: ``OUT`` 0; ``DOUBTFUL`` ``doubtful_availability``; sem registo 1.

``absent_minutes_share = Σ partilha_minutos·(1 − disponibilidade)`` e ``absent_attack_share``
idem com a partilha ofensiva. Multiplicadores, limitados a ``[multiplier_floor,
multiplier_cap]``::

    ataque = (1 − F)·(1 − absence_attack_beta·absent_attack_share)
    defesa = (1 + fatigue_defence_factor·F)·(1 + absence_defence_beta·absent_minutes_share)

Os coeficientes são priors documentados, não calibrados: a calibrar pelo log-loss fora da
amostra (o walk-forward aplica o mesmo contexto, ver ``walk_forward_oos(adjust=…)``). Dados em
falta nunca são inventados: a componente fica neutra (0) e a flag diz porquê
(``LINEUP_UNCONFIRMED``, ``PLAYER_DATA_MISSING``, ``CONTEXT_WINDOW_INCOMPLETE``,
``TRAVEL_UNKNOWN``).

Causalidade: todas as entradas passam por :func:`~evquant.normalization_alignment.asof.filter_asof`
com o padrão ``effective_ts <= t_decision < kickoff`` (``CausalityViolationError`` se
``t_decision >= kickoff``); registos posteriores são contados (``future_excluded``) e nunca
usados. Sem I/O, sem relógio, sem estado global.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta

from evquant.core_contracts.errors import CausalityViolationError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import (
    CONTEXT_VERSION,
    AvailabilityStatus,
    ContextKind,
    MatchContext,
    MatchFixture,
    MatchResult,
    PlayerAvailability,
    PlayerMatchStats,
    TeamContext,
)
from evquant.core_contracts.timeutils import ensure_utc
from evquant.normalization_alignment.asof import filter_asof

EARTH_RADIUS_KM = 6371.0088
_SECONDS_PER_DAY = 86400.0
_KIND_ORDER = {ContextKind.INJURY: 0, ContextKind.SUSPENSION: 1, ContextKind.LINEUP: 2}


@dataclass(frozen=True, slots=True)
class ContextConfig:
    """Priors do contexto (frações; 0.02 = 2 % de golos esperados). Ver o docstring do módulo."""

    window_days: int = 14
    rest_reference_hours: float = 72.0
    rest_penalty_per_hour: float = 0.0015
    density_baseline: int = 3
    density_penalty_per_match: float = 0.02
    travel_penalty_per_1000km: float = 0.02
    travel_penalty_cap: float = 0.04
    fatigue_cap: float = 0.15
    fatigue_defence_factor: float = 0.5
    stats_lookback_days: int = 365
    stats_half_life_days: float = 120.0
    min_team_matches: int = 5
    bench_expected_minutes: float = 25.0
    doubtful_availability: float = 0.5
    absence_attack_beta: float = 0.35
    absence_defence_beta: float = 0.25
    multiplier_floor: float = 0.7
    multiplier_cap: float = 1.3

    def __post_init__(self) -> None:
        if not 1 <= self.window_days <= 60:
            raise ValueError(f"window_days em [1, 60], recebido {self.window_days}")
        if self.density_baseline < 0 or self.min_team_matches < 1:
            raise ValueError("density_baseline >= 0 e min_team_matches >= 1")
        if self.stats_lookback_days < 1:
            raise ValueError("stats_lookback_days >= 1")
        positive = {
            "rest_reference_hours": self.rest_reference_hours,
            "stats_half_life_days": self.stats_half_life_days,
            "bench_expected_minutes": self.bench_expected_minutes,
        }
        for name, value in positive.items():
            if not math.isfinite(value) or value <= 0.0:
                raise ValueError(f"{name} tem de ser > 0, recebido {value!r}")
        unit = {
            "rest_penalty_per_hour": self.rest_penalty_per_hour,
            "density_penalty_per_match": self.density_penalty_per_match,
            "travel_penalty_per_1000km": self.travel_penalty_per_1000km,
            "travel_penalty_cap": self.travel_penalty_cap,
            "fatigue_cap": self.fatigue_cap,
            "fatigue_defence_factor": self.fatigue_defence_factor,
            "doubtful_availability": self.doubtful_availability,
            "absence_attack_beta": self.absence_attack_beta,
            "absence_defence_beta": self.absence_defence_beta,
        }
        for name, value in unit.items():
            if not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} tem de estar em [0, 1], recebido {value!r}")
        floor, cap = self.multiplier_floor, self.multiplier_cap
        if not (math.isfinite(floor) and math.isfinite(cap) and 0.0 < floor <= 1.0 <= cap):
            raise ValueError(f"limites dos multiplicadores inválidos: [{floor}, {cap}]")


@dataclass(frozen=True, slots=True)
class ScheduleCoverage:
    """O que o calendário cobre: desde ``start_utc`` e se inclui todas as competições.

    Um CSV só de liga (Football-Data) tem ``all_competitions = False``: taças e provas europeias
    não aparecem, a fadiga fica subestimada e o contexto leva ``CONTEXT_WINDOW_INCOMPLETE``."""

    start_utc: datetime
    all_competitions: bool

    def __post_init__(self) -> None:
        ensure_utc(self.start_utc, field="start_utc")


@dataclass(frozen=True, slots=True)
class ContextReport:
    context: MatchContext
    future_excluded: int


def haversine_km(a: tuple[float, float], b: tuple[float, float]) -> float:
    """Distância de círculo máximo entre ``(lat, lon)`` em graus decimais."""
    for lat, lon in (a, b):
        if not (
            math.isfinite(lat) and math.isfinite(lon) and -90 <= lat <= 90 and -180 <= lon <= 180
        ):
            raise ValueError(f"coordenadas inválidas: ({lat!r}, {lon!r})")
    phi1, phi2 = math.radians(a[0]), math.radians(b[0])
    dphi = phi2 - phi1
    dlambda = math.radians(b[1] - a[1])
    h = math.sin(dphi / 2.0) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * math.asin(min(1.0, math.sqrt(h)))


def compute_match_context(
    fixture: MatchFixture,
    *,
    t_decision_utc: datetime,
    schedule: Sequence[MatchResult],
    coverage: ScheduleCoverage,
    venues: Mapping[str, tuple[float, float]] | None = None,
    availability: Sequence[PlayerAvailability] = (),
    player_stats: Sequence[PlayerMatchStats] = (),
    config: ContextConfig | None = None,
) -> ContextReport:
    """Contexto causal do jogo em ``t_decision_utc`` (sem bases λ: ver :func:`with_lambda_base`).

    ``schedule``: jogos disputados (de qualquer competição coberta) com o instante em que o
    resultado ficou conhecido; ``venues``: ``team_id → (lat, lon)`` do estádio."""
    cfg = config or ContextConfig()
    t_dec = ensure_utc(t_decision_utc, field="t_decision_utc")
    kickoff = fixture.kickoff_utc
    if t_dec >= kickoff:
        raise CausalityViolationError(
            f"{fixture.match_id}: t_decision {t_dec.isoformat()} não é anterior ao kickoff"
        )
    played = filter_asof(
        (r for r in schedule if r.match_id != fixture.match_id and r.kickoff_utc < kickoff),
        t_decision_utc=t_dec,
        effective_ts=lambda r: r.effective_ts_utc,
        kickoff_utc=kickoff,
    )
    stats = filter_asof(
        (s for s in player_stats if s.kickoff_utc < kickoff),
        t_decision_utc=t_dec,
        effective_ts=lambda s: s.effective_ts_utc,
        kickoff_utc=kickoff,
    )
    available = filter_asof(
        (a for a in availability if a.match_id == fixture.match_id),
        t_decision_utc=t_dec,
        effective_ts=lambda a: a.effective_ts_utc,
        kickoff_utc=kickoff,
    )
    window_start = kickoff - timedelta(days=cfg.window_days)
    incomplete = not coverage.all_competitions or coverage.start_utc > window_start
    travel = _travel_km(fixture, venues)
    teams = []
    for team_id, travel_km in ((fixture.home_team_id, 0.0), (fixture.away_team_id, travel)):
        teams.append(
            _team_context(
                team_id,
                fixture=fixture,
                t_dec=t_dec,
                played=played.records,
                stats=[s for s in stats.records if s.team_id == team_id],
                availability=[a for a in available.records if a.team_id == team_id],
                travel_km=travel_km,
                window_incomplete=incomplete,
                config=cfg,
            )
        )
    context = MatchContext(
        context_version=CONTEXT_VERSION,
        t_decision_utc=t_dec,
        window_days=cfg.window_days,
        home=teams[0],
        away=teams[1],
    )
    excluded = played.future_excluded + stats.future_excluded + available.future_excluded
    return ContextReport(context=context, future_excluded=excluded)


def lambda_multipliers(context: MatchContext) -> tuple[float, float]:
    """``(fator de λ, fator de μ)`` = ``(casa.ataque·fora.defesa, fora.ataque·casa.defesa)``."""
    return (
        context.home.attack_multiplier * context.away.defence_multiplier,
        context.away.attack_multiplier * context.home.defence_multiplier,
    )


def with_lambda_base(context: MatchContext, lambda_home: float, lambda_away: float) -> MatchContext:
    """O mesmo contexto com as intensidades do modelo antes do ajuste (para auditoria)."""
    return context.model_copy(
        update={"lambda_home_base": float(lambda_home), "lambda_away_base": float(lambda_away)}
    )


# --------------------------------------------------------------------------- internos


def _travel_km(
    fixture: MatchFixture, venues: Mapping[str, tuple[float, float]] | None
) -> float | None:
    if venues is None:
        return None
    home = venues.get(fixture.home_team_id)
    away = venues.get(fixture.away_team_id)
    if home is None or away is None:
        return None
    return haversine_km(away, home)


def _clip(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


def _team_context(
    team_id: str,
    *,
    fixture: MatchFixture,
    t_dec: datetime,
    played: Sequence[MatchResult],
    stats: Sequence[PlayerMatchStats],
    availability: Sequence[PlayerAvailability],
    travel_km: float | None,
    window_incomplete: bool,
    config: ContextConfig,
) -> TeamContext:
    kickoff = fixture.kickoff_utc
    own = sorted(
        (r for r in played if team_id in (r.home_team_id, r.away_team_id)),
        key=lambda r: (r.kickoff_utc, r.match_id),
    )
    rest_hours = (kickoff - own[-1].kickoff_utc).total_seconds() / 3600.0 if own else None
    window_start = kickoff - timedelta(days=config.window_days)
    in_window = sum(1 for r in own if r.kickoff_utc >= window_start)
    flags: list[QualityFlag] = []
    if window_incomplete:
        flags.append(QualityFlag.CONTEXT_WINDOW_INCOMPLETE)

    rest_term = 0.0
    if rest_hours is not None and rest_hours < config.rest_reference_hours:
        rest_term = config.rest_penalty_per_hour * (config.rest_reference_hours - rest_hours)
    density_term = config.density_penalty_per_match * max(0, in_window - config.density_baseline)
    travel_term = 0.0
    if travel_km is None:
        flags.append(QualityFlag.TRAVEL_UNKNOWN)
    else:
        travel_term = min(
            config.travel_penalty_cap, config.travel_penalty_per_1000km * travel_km / 1000.0
        )
    fatigue = min(config.fatigue_cap, rest_term + density_term + travel_term)

    shares = _shares(stats, kickoff=kickoff, t_dec=t_dec, config=config)
    confirmed, status = _availability(availability)
    if not confirmed:
        flags.append(QualityFlag.LINEUP_UNCONFIRMED)
    absent_minutes: float | None = None
    absent_attack: float | None = None
    if shares.minutes is None or shares.attack is None:
        flags.append(QualityFlag.PLAYER_DATA_MISSING)
    if shares.minutes is not None:
        players = set(shares.minutes) | set(shares.attack or {})
        avail = {
            p: _player_availability(p, confirmed, status, shares.avg_minutes, config)
            for p in sorted(players)
        }
        absent_minutes = _absent(shares.minutes, avail)
        if shares.attack is not None:
            absent_attack = _absent(shares.attack, avail)

    floor, cap = config.multiplier_floor, config.multiplier_cap
    attack = (1.0 - fatigue) * (1.0 - config.absence_attack_beta * (absent_attack or 0.0))
    defence = (1.0 + config.fatigue_defence_factor * fatigue) * (
        1.0 + config.absence_defence_beta * (absent_minutes or 0.0)
    )
    return TeamContext(
        team_id=team_id,
        rest_hours=rest_hours,
        matches_window=in_window,
        travel_km=travel_km,
        lineup_confirmed=confirmed,
        absent_minutes_share=absent_minutes,
        absent_attack_share=absent_attack,
        fatigue=fatigue,
        attack_multiplier=_clip(attack, floor, cap),
        defence_multiplier=_clip(defence, floor, cap),
        flags=tuple(flags),
    )


@dataclass(frozen=True, slots=True)
class _Shares:
    minutes: dict[str, float] | None
    attack: dict[str, float] | None
    avg_minutes: dict[str, float]


def _shares(
    stats: Sequence[PlayerMatchStats], *, kickoff: datetime, t_dec: datetime, config: ContextConfig
) -> _Shares:
    """Partilhas ponderadas (decaimento exponencial) de minutos e de envolvimento ofensivo."""
    oldest = kickoff - timedelta(days=config.stats_lookback_days)
    by_match: dict[str, list[PlayerMatchStats]] = {}
    for record in stats:
        if record.kickoff_utc >= oldest:
            by_match.setdefault(record.match_id, []).append(record)
    weights = {
        match_id: 0.5
        ** (
            (t_dec - rows[0].kickoff_utc).total_seconds()
            / _SECONDS_PER_DAY
            / config.stats_half_life_days
        )
        for match_id, rows in by_match.items()
    }
    minutes: dict[str, float] = {}
    played_weight: dict[str, float] = {}
    attack: dict[str, float] = {}
    complete = 0
    for match_id in sorted(by_match):
        rows = sorted(by_match[match_id], key=lambda r: r.player_id)
        weight = weights[match_id]
        for row in rows:
            minutes[row.player_id] = minutes.get(row.player_id, 0.0) + weight * row.minutes
            if row.minutes > 0:
                played_weight[row.player_id] = played_weight.get(row.player_id, 0.0) + weight
        if all(row.attack_involvement is not None for row in rows):
            complete += 1
            for row in rows:
                value = row.attack_involvement or 0.0
                attack[row.player_id] = attack.get(row.player_id, 0.0) + weight * value
    avg = {p: minutes[p] / w for p, w in played_weight.items() if w > 0.0}
    minute_share = _normalised(minutes) if len(by_match) >= config.min_team_matches else None
    attack_share = _normalised(attack) if complete >= config.min_team_matches else None
    return _Shares(minutes=minute_share, attack=attack_share, avg_minutes=avg)


def _normalised(values: Mapping[str, float]) -> dict[str, float] | None:
    total = math.fsum(values.values())
    if total <= 0.0:
        return None
    return {key: value / total for key, value in sorted(values.items())}


def _availability(
    records: Sequence[PlayerAvailability],
) -> tuple[bool, dict[str, PlayerAvailability]]:
    """Onze confirmado? e o registo mais recente por jogador (onze > castigo > lesão no empate)."""
    latest: dict[str, PlayerAvailability] = {}
    for record in records:
        best = latest.get(record.player_id)
        key = (record.effective_ts_utc, _KIND_ORDER[record.kind])
        if best is None or key > (best.effective_ts_utc, _KIND_ORDER[best.kind]):
            latest[record.player_id] = record
    confirmed = any(
        r.kind is ContextKind.LINEUP and r.status is AvailabilityStatus.STARTING for r in records
    )
    return confirmed, latest


def _player_availability(
    player_id: str,
    confirmed: bool,
    status: Mapping[str, PlayerAvailability],
    avg_minutes: Mapping[str, float],
    config: ContextConfig,
) -> float:
    record = status.get(player_id)
    if confirmed:
        if record is None or record.kind is not ContextKind.LINEUP:
            return 0.0
        if record.status is AvailabilityStatus.STARTING:
            return 1.0
        usual = avg_minutes.get(player_id)
        return 1.0 if usual is None else min(1.0, config.bench_expected_minutes / usual)
    if record is None:
        return 1.0
    if record.status is AvailabilityStatus.OUT:
        return 0.0
    if record.status is AvailabilityStatus.DOUBTFUL:
        return config.doubtful_availability
    return 1.0


def _absent(shares: Mapping[str, float], availability: Mapping[str, float]) -> float:
    total = math.fsum(share * (1.0 - availability.get(p, 1.0)) for p, share in shares.items())
    return _clip(total, 0.0, 1.0)
