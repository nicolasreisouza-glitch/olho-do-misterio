"""Forças ofensivas e defensivas por golos esperados (npxG e xGOT), separadas casa/fora.

Entradas: :class:`TeamMatchXg` (uma linha por equipa e jogo), filtradas as-of
(``effective_ts_utc <= t_decision_utc``) com :func:`filter_asof`. Nada do futuro entra.

Rácios (1 = média da liga), por métrica M ∈ {npxG, xGOT}, com decaimento w = exp(−ξ·dias) e
encolhimento para a média com ``prior_matches`` pseudo-jogos (média a posteriori de um prior
conjugado centrado na liga):

    L_casa = média ponderada de M_for das equipas da casa; L_fora = idem das de fora
    ataque_casa[t]   = m̂(M_for de t em casa)  / L_casa
    sofre_casa[t]    = m̂(M_against de t em casa) / L_fora
    ataque_fora[t]   = m̂(M_for de t fora)     / L_fora
    sofre_fora[t]    = m̂(M_against de t fora) / L_casa
    m̂ = (Σ w·x + k·L) / (Σ w + k)

O xGOT entra como termo de finalização: rácio final = r_npxG^(1−κ) · r_xGOT^κ quando a equipa
tem xGOT nesse contexto; sem xGOT, κ = 0 e ``XGOT_MISSING``. Sem npxG o jogo não conta para a
equipa (``XG_MISSING``). Equipas sem jogos ou com menos de ``min_matches`` num contexto ficam na
média / encolhidas e marcadas com ``INSUFFICIENT_HISTORY``.

Os rácios são relativos: :func:`blend_goal_rates` combina-os com as intensidades do Dixon-Coles
em espaço log (λ = λ_DC^(1−ω) · (λ₀·rácio)^ω, λ₀ = intensidade média da liga no DC), pelo que a
escala do npxG (sem penáltis) nunca é confundida com a de golos.

Sem I/O, sem relógio, sem estado global mutável.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Final

import numpy as np
from numpy.typing import NDArray

from evquant.core_contracts.errors import ModelFitError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import TeamMatchXg
from evquant.core_contracts.timeutils import ensure_utc, epoch_microseconds
from evquant.normalization_alignment.asof import filter_asof

_MICROS_PER_DAY: Final = 86_400 * 1_000_000
CONSISTENCY_TOLERANCE: Final = 1e-9


@dataclass(frozen=True, slots=True)
class XgConfig:
    xi_per_day: float = 0.0019
    prior_matches: float = 4.0
    xgot_weight: float = 0.25
    min_matches: int = 4

    def __post_init__(self) -> None:
        if not math.isfinite(self.xi_per_day) or self.xi_per_day < 0.0:
            raise ValueError(f"xi_per_day tem de ser finito e >= 0, recebido {self.xi_per_day}")
        if not math.isfinite(self.prior_matches) or self.prior_matches <= 0.0:
            raise ValueError(f"prior_matches tem de ser > 0, recebido {self.prior_matches}")
        if not (math.isfinite(self.xgot_weight) and 0.0 <= self.xgot_weight <= 1.0):
            raise ValueError(f"xgot_weight tem de estar em [0, 1], recebido {self.xgot_weight}")
        if self.min_matches < 1:
            raise ValueError(f"min_matches tem de ser >= 1, recebido {self.min_matches}")


def _flags(*groups: Sequence[QualityFlag]) -> tuple[QualityFlag, ...]:
    return tuple(sorted({f for group in groups for f in group}, key=lambda f: f.value))


def _readonly(values: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.array(values, dtype=np.float64)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, slots=True, eq=False)
class VenueRatings:
    """Rácios de uma condição (casa ou fora) por equipa: ataque, concessão e jogos usados."""

    attack: NDArray[np.float64]
    concede: NDArray[np.float64]
    matches: tuple[int, ...]
    xgot_matches: tuple[int, ...]


@dataclass(frozen=True, slots=True, eq=False)
class XgStrengths:
    """Forças xG as-of. ``available`` falso ⇔ sem nenhum npxG elegível (rácios todos 1)."""

    teams: tuple[str, ...]
    home: VenueRatings
    away: VenueRatings
    league_home_npxg: float | None
    league_away_npxg: float | None
    t_decision_utc: datetime
    max_input_effective_ts_utc: datetime | None
    rows_used: int
    future_excluded: int
    config: XgConfig
    flags: tuple[QualityFlag, ...]

    @property
    def available(self) -> bool:
        return self.rows_used > 0

    def index(self, team_id: str) -> int | None:
        try:
            return self.teams.index(team_id)
        except ValueError:
            return None


def _check_consistency(rows: Sequence[TeamMatchXg]) -> None:
    """As duas linhas de um jogo têm de concordar (o for de uma é o against da outra)."""
    by_match: dict[str, list[TeamMatchXg]] = {}
    for row in rows:
        by_match.setdefault(row.match_id, []).append(row)
    for match_id, pair in by_match.items():
        if len(pair) > 2 or len({r.team_id for r in pair}) != len(pair):
            raise ValueError(f"{match_id}: linhas xG repetidas ou a mais ({len(pair)})")
        if len(pair) != 2:
            continue
        first, second = pair
        if first.is_home == second.is_home or first.opponent_id != second.team_id:
            raise ValueError(f"{match_id}: linhas xG incoerentes (casa/fora ou adversário)")
        for mine, theirs in (
            (first.npxg_for, second.npxg_against),
            (first.npxg_against, second.npxg_for),
            (first.xgot_for, second.xgot_against),
            (first.xgot_against, second.xgot_for),
        ):
            if (
                mine is not None
                and theirs is not None
                and abs(mine - theirs) > (CONSISTENCY_TOLERANCE)
            ):
                raise ValueError(f"{match_id}: métricas contraditórias {mine} vs {theirs}")


def _shrunk_ratio(
    values: NDArray[np.float64],
    weights: NDArray[np.float64],
    groups: NDArray[np.int64],
    n_groups: int,
    league: float,
    prior: float,
) -> NDArray[np.float64]:
    total = np.bincount(groups, weights=weights * values, minlength=n_groups)
    mass = np.bincount(groups, weights=weights, minlength=n_groups)
    return ((total + prior * league) / (mass + prior)) / league


@dataclass(frozen=True, slots=True)
class _Metric:
    team: NDArray[np.int64]
    home: NDArray[np.bool_]
    w: NDArray[np.float64]
    value_for: NDArray[np.float64]
    value_against: NDArray[np.float64]


def _metric_ratios(
    metric: _Metric, n_teams: int, prior: float
) -> tuple[VenueRatings, VenueRatings, float, float] | None:
    if metric.team.size == 0:
        return None
    home, away = metric.home, ~metric.home
    w = metric.w
    if not (bool(home.any()) and bool(away.any())):
        return None
    league_home = float(np.dot(w[home], metric.value_for[home])) / float(w[home].sum())
    league_away = float(np.dot(w[away], metric.value_for[away])) / float(w[away].sum())
    if not (league_home > 0.0 and league_away > 0.0):
        return None

    def venue(mask: NDArray[np.bool_], own: float, rival: float) -> VenueRatings:
        team = metric.team[mask]
        counts = tuple(int(c) for c in np.bincount(team, minlength=n_teams).tolist())
        return VenueRatings(
            attack=_readonly(
                _shrunk_ratio(metric.value_for[mask], w[mask], team, n_teams, own, prior)
            ),
            concede=_readonly(
                _shrunk_ratio(metric.value_against[mask], w[mask], team, n_teams, rival, prior)
            ),
            matches=counts,
            xgot_matches=counts,
        )

    return (
        venue(home, league_home, league_away),
        venue(away, league_away, league_home),
        league_home,
        league_away,
    )


def _collect(
    rows: Sequence[TeamMatchXg],
    index: dict[str, int],
    t_us: int,
    xi: float,
    attr_for: str,
    attr_against: str,
) -> tuple[_Metric, int]:
    keep = [
        r for r in rows if getattr(r, attr_for) is not None and getattr(r, attr_against) is not None
    ]
    days = np.array(
        [(t_us - epoch_microseconds(r.kickoff_utc)) / _MICROS_PER_DAY for r in keep],
        dtype=np.float64,
    )
    metric = _Metric(
        team=np.array([index[r.team_id] for r in keep], dtype=np.int64),
        home=np.array([r.is_home for r in keep], dtype=np.bool_),
        w=np.exp(-xi * days),
        value_for=np.array([getattr(r, attr_for) for r in keep], dtype=np.float64),
        value_against=np.array([getattr(r, attr_against) for r in keep], dtype=np.float64),
    )
    return metric, len(rows) - len(keep)


def xg_strengths(
    rows: Sequence[TeamMatchXg],
    *,
    t_decision_utc: datetime,
    config: XgConfig | None = None,
) -> XgStrengths:
    """Rácios xG as-of. Nunca levanta por falta de métricas: degrada com flags."""
    cfg = config or XgConfig()
    t_dec = ensure_utc(t_decision_utc, field="t_decision_utc")
    eligible = filter_asof(rows, t_decision_utc=t_dec, effective_ts=lambda r: r.effective_ts_utc)
    usable = eligible.records
    _check_consistency(usable)
    teams = tuple(sorted({r.team_id for r in usable} | {r.opponent_id for r in usable}))
    index = {team: i for i, team in enumerate(teams)}
    n = len(teams)
    t_us = epoch_microseconds(t_dec)
    npxg, npxg_missing = _collect(usable, index, t_us, cfg.xi_per_day, "npxg_for", "npxg_against")
    xgot, xgot_missing = _collect(usable, index, t_us, cfg.xi_per_day, "xgot_for", "xgot_against")
    flags: list[QualityFlag] = list(eligible.flags)
    if npxg_missing:
        flags.append(QualityFlag.XG_MISSING)
    if xgot_missing and cfg.xgot_weight > 0.0:  # κ = 0: o xGOT não é usado, não falta
        flags.append(QualityFlag.XGOT_MISSING)

    base = _metric_ratios(npxg, n, cfg.prior_matches)
    ones = np.ones(n, dtype=np.float64)
    zeros = tuple(0 for _ in range(n))
    if base is None:
        neutral = VenueRatings(_readonly(ones), _readonly(ones), zeros, zeros)
        return XgStrengths(
            teams=teams,
            home=neutral,
            away=neutral,
            league_home_npxg=None,
            league_away_npxg=None,
            t_decision_utc=t_dec,
            max_input_effective_ts_utc=eligible.max_effective_ts_utc,
            rows_used=0,
            future_excluded=eligible.future_excluded,
            config=cfg,
            flags=_flags(flags, (QualityFlag.XG_MISSING, QualityFlag.INSUFFICIENT_HISTORY)),
        )
    home, away, league_home, league_away = base
    finishing = _metric_ratios(xgot, n, cfg.prior_matches) if cfg.xgot_weight > 0.0 else None
    if finishing is not None:
        kappa = cfg.xgot_weight
        f_home, f_away, _, _ = finishing

        def combine(base_v: VenueRatings, fin_v: VenueRatings) -> VenueRatings:
            has = np.array([c > 0 for c in fin_v.matches], dtype=np.bool_)
            k = np.where(has, kappa, 0.0)
            return VenueRatings(
                attack=_readonly(base_v.attack ** (1.0 - k) * fin_v.attack**k),
                concede=_readonly(base_v.concede ** (1.0 - k) * fin_v.concede**k),
                matches=base_v.matches,
                xgot_matches=fin_v.matches,
            )

        home, away = combine(home, f_home), combine(away, f_away)
    else:
        home = VenueRatings(home.attack, home.concede, home.matches, zeros)
        away = VenueRatings(away.attack, away.concede, away.matches, zeros)
        if cfg.xgot_weight > 0.0:
            flags.append(QualityFlag.XGOT_MISSING)
    return XgStrengths(
        teams=teams,
        home=home,
        away=away,
        league_home_npxg=league_home,
        league_away_npxg=league_away,
        t_decision_utc=t_dec,
        max_input_effective_ts_utc=eligible.max_effective_ts_utc,
        rows_used=int(npxg.team.size),
        future_excluded=eligible.future_excluded,
        config=cfg,
        flags=_flags(flags),
    )


@dataclass(frozen=True, slots=True)
class XgRatios:
    """Multiplicadores das intensidades (1 = média) para um jogo e as flags da equipa."""

    home: float
    away: float
    available: bool
    flags: tuple[QualityFlag, ...]


def xg_match_ratios(strengths: XgStrengths, home_team_id: str, away_team_id: str) -> XgRatios:
    """``home = ataque_casa[c]·sofre_fora[f]``, ``away = ataque_fora[f]·sofre_casa[c]``."""
    if home_team_id == away_team_id:
        raise ValueError(f"casa e fora iguais: {home_team_id!r}")
    hi = strengths.index(home_team_id)
    ai = strengths.index(away_team_id)
    if not strengths.available or hi is None or ai is None:
        return XgRatios(
            1.0,
            1.0,
            False,
            _flags(strengths.flags, (QualityFlag.XG_MISSING, QualityFlag.INSUFFICIENT_HISTORY)),
        )
    minimum = strengths.config.min_matches
    thin = strengths.home.matches[hi] < minimum or strengths.away.matches[ai] < minimum
    no_xgot = strengths.config.xgot_weight > 0.0 and (
        strengths.home.xgot_matches[hi] == 0 or strengths.away.xgot_matches[ai] == 0
    )
    extra: list[QualityFlag] = []
    if thin:
        extra.append(QualityFlag.INSUFFICIENT_HISTORY)
    if no_xgot:
        extra.append(QualityFlag.XGOT_MISSING)
    return XgRatios(
        home=float(strengths.home.attack[hi] * strengths.away.concede[ai]),
        away=float(strengths.away.attack[ai] * strengths.home.concede[hi]),
        available=True,
        flags=_flags(strengths.flags, extra),
    )


def blend_goal_rates(
    lambda_home: float,
    lambda_away: float,
    *,
    base_home: float,
    base_away: float,
    ratios: XgRatios,
    weight: float,
) -> tuple[float, float, float]:
    """``(λ, μ, ω efetivo)``: média geométrica ponderada entre o DC e o xG (ω = 0 sem xG)."""
    for name, value in (
        ("lambda_home", lambda_home),
        ("lambda_away", lambda_away),
        ("base_home", base_home),
        ("base_away", base_away),
    ):
        if not (math.isfinite(value) and value > 0.0):
            raise ModelFitError(f"{name} tem de ser finito e > 0, recebido {value!r}")
    if not (math.isfinite(weight) and 0.0 <= weight <= 1.0):
        raise ValueError(f"weight tem de estar em [0, 1], recebido {weight}")
    omega = weight if ratios.available else 0.0
    if omega == 0.0:
        return lambda_home, lambda_away, 0.0
    xg_home = base_home * ratios.home
    xg_away = base_away * ratios.away
    lam = math.exp((1.0 - omega) * math.log(lambda_home) + omega * math.log(xg_home))
    mu = math.exp((1.0 - omega) * math.log(lambda_away) + omega * math.log(xg_away))
    return lam, mu, omega
