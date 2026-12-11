"""Modelo de Dixon-Coles (1997) com decaimento temporal e correção τ — núcleo funcional puro.

Modelo
------
Golos da casa X ~ Poisson(λ) e de fora Y ~ Poisson(μ), com

    log λ = c + h + a[casa] − d[fora]
    log μ = c     + a[fora] − d[casa]

``c`` intercepto, ``h`` vantagem de casa, ``a`` ataque e ``d`` defesa (maior = defende melhor).
Identificabilidade: Σa = 0 e Σd = 0 (a última equipa vale −Σ das restantes). Dependência nos
placares baixos:

    P(x, y) = τ(x, y) · Pois(x; λ) · Pois(y; μ)
    τ(0,0) = 1 − λμρ,  τ(0,1) = 1 + λρ,  τ(1,0) = 1 + μρ,  τ(1,1) = 1 − ρ,  τ = 1 nos restantes.

A correção preserva a massa (Σ τ·P = 1 exatamente), logo a matriz só é renormalizada pela cauda
truncada da grelha de golos.

Estimação
---------
MAP ponderado (prior gaussiano fraco N(0, 1/(2·ridge)) em ``a`` e ``d``), normalizado por W:

    f(θ) = −(1/W) Σ_i w_i [log τ_i + x_i log λ_i − λ_i + y_i log μ_i − μ_i] + ridge·(Σa² + Σd²)
    w_i = exp(−ξ·Δ_i),  Δ_i = dias entre o kickoff do jogo i e ``t_decision_utc``,  W = Σ w_i

(Dixon & Coles: ξ ≈ 0,0065 por meia-semana ≈ 0,0019 por dia). Gradiente analítico, L-BFGS-B
com limites. τ ≤ 0 num jogo observado é inadmissível: abaixo de ε o log usa a continuação de
Taylor de 2.ª ordem (finita e com derivada crescente, uma barreira suave), e o ótimo só é aceite
com todos os τ observados acima de ε.

Política de falha
-----------------
* Entradas causais: só resultados com ``effective_ts_utc <= t_decision_utc`` (``filter_asof``).
* Histórico abaixo de ``min_matches``: não otimiza; solução estável documentada
  (``INSUFFICIENT_HISTORY`` + ``MODEL_FALLBACK_PRIOR``).
* Não convergência (``success`` falso, gradiente projetado acima da tolerância, parâmetro colado
  a um limite de força, τ observado ≤ ε ou valores não finitos): último ajuste válido anterior
  (``MODEL_FALLBACK_PREVIOUS``) ou, sem ele, a solução estável (``MODEL_FALLBACK_PRIOR``),
  sempre com ``MODEL_NOT_CONVERGED``. Nunca falha em silêncio.
* Solução estável: forças nulas (todas as equipas na média), ``c = log`` da média ponderada de
  golos da equipa de fora, ``h = log(média casa / média fora)`` e ``ρ = 0`` (logo λ e μ são as
  médias ponderadas da liga em casa e fora).
* Zero jogos elegíveis ou matriz impossível (τ ≤ 0 na previsão): :class:`ModelFitError`.

Mercados
--------
:func:`market_probabilities` deriva 1X2, Over/Under e Asian Handicap (linhas de quarto
incluídas) da matriz de placares; o DNB é o AH 0 (:data:`DNB_MARKET`). Para mercados de duas
vias devolve as probabilidades dos cinco resultados de cada seleção e a probabilidade sem push
``q = A/(A + B)`` (A = ganha + meio ganho/2, B = perde + meio perdido/2), que é a que o
de-vigging de um mercado justo devolveria. A matriz e os mercados são calculados com somas
sequenciais em ordem fixa, iguais às de ``app/quant.js`` (paridade bit a bit).

Sem I/O, sem relógio, sem estado global mutável.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Final

import numpy as np
from numpy.typing import NDArray
from scipy import optimize

from evquant.core_contracts.errors import CausalityViolationError, ModelFitError
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.schemas import MarketKey, MarketKind, MatchResult
from evquant.core_contracts.timeutils import (
    ensure_utc,
    epoch_microseconds,
    require_decision_window,
)
from evquant.normalization_alignment.asof import filter_asof

MODEL_VERSION: Final = "dixon-coles/1"
DNB_MARKET: Final = MarketKey(kind=MarketKind.ASIAN_HANDICAP, line=0.0)
TAU_FLOOR: Final = 1e-6
DEFAULT_TAIL_TOLERANCE: Final = 1e-10
MIN_GRID_GOALS: Final = 10
MAX_GRID_GOALS: Final = 30
MATRIX_SUM_TOLERANCE: Final = 1e-12
_MICROS_PER_DAY: Final = 86_400 * 1_000_000
_BOUND_EPS: Final = 1e-7


# --------------------------------------------------------------------------- configuração


@dataclass(frozen=True, slots=True)
class DCConfig:
    """Parâmetros do ajuste (todos auditáveis e incluídos no ``config_hash`` do gerador)."""

    xi_per_day: float = 0.0019
    ridge: float = 1e-3
    rho_bounds: tuple[float, float] = (-0.3, 0.3)
    strength_bound: float = 3.0
    min_matches: int = 40
    min_team_matches: int = 6
    max_iter: int = 500
    convergence_gtol: float = 1e-5

    def __post_init__(self) -> None:
        if not math.isfinite(self.xi_per_day) or self.xi_per_day < 0.0:
            raise ValueError(f"xi_per_day tem de ser finito e >= 0, recebido {self.xi_per_day}")
        if not math.isfinite(self.ridge) or self.ridge < 0.0:
            raise ValueError(f"ridge tem de ser finito e >= 0, recebido {self.ridge}")
        lo, hi = self.rho_bounds
        if not (math.isfinite(lo) and math.isfinite(hi) and -1.0 < lo < 0.0 < hi < 1.0):
            raise ValueError(f"rho_bounds tem de cumprir −1 < lo < 0 < hi < 1, recebido {lo, hi}")
        if not math.isfinite(self.strength_bound) or self.strength_bound <= 0.0:
            raise ValueError(f"strength_bound tem de ser > 0, recebido {self.strength_bound}")
        if self.min_matches < 1 or self.min_team_matches < 0 or self.max_iter < 1:
            raise ValueError("min_matches >= 1, min_team_matches >= 0 e max_iter >= 1")
        if not math.isfinite(self.convergence_gtol) or self.convergence_gtol <= 0.0:
            raise ValueError(f"convergence_gtol tem de ser > 0, recebido {self.convergence_gtol}")


class FitStatus(StrEnum):
    FITTED = "fitted"
    FALLBACK_PREVIOUS = "fallback_previous"
    FALLBACK_PRIOR = "fallback_prior"


def _flags(*groups: Sequence[QualityFlag] | frozenset[QualityFlag]) -> tuple[QualityFlag, ...]:
    return tuple(sorted({f for group in groups for f in group}, key=lambda f: f.value))


def _readonly(values: NDArray[np.float64]) -> NDArray[np.float64]:
    out = np.array(values, dtype=np.float64)
    out.setflags(write=False)
    return out


@dataclass(frozen=True, slots=True, eq=False)
class DCFit:
    """Ajuste auditável. ``t_decision_utc`` é o instante da informação: só pode servir decisões
    em ``t >= t_decision_utc``. ``attack``/``defence`` são só-de-leitura e somam 0."""

    competition_id: str
    teams: tuple[str, ...]
    attack: NDArray[np.float64]
    defence: NDArray[np.float64]
    intercept: float
    home_advantage: float
    rho: float
    t_decision_utc: datetime
    max_input_effective_ts_utc: datetime | None
    n_matches: int
    weight_sum: float
    team_matches: tuple[int, ...]
    objective: float | None
    status: FitStatus
    iterations: int
    future_excluded: int
    config: DCConfig
    flags: tuple[QualityFlag, ...]
    _index: dict[str, int] = field(repr=False, compare=False)

    @property
    def converged(self) -> bool:
        return self.status is FitStatus.FITTED

    @property
    def model_version(self) -> str:
        return MODEL_VERSION

    def team_index(self, team_id: str) -> int | None:
        return self._index.get(team_id)

    def thin_teams(self) -> tuple[str, ...]:
        """Equipas com menos de ``min_team_matches`` jogos elegíveis."""
        minimum = self.config.min_team_matches
        return tuple(t for t, n in zip(self.teams, self.team_matches, strict=True) if n < minimum)


def _make_fit(
    *,
    competition_id: str,
    teams: tuple[str, ...],
    attack: NDArray[np.float64],
    defence: NDArray[np.float64],
    intercept: float,
    home_advantage: float,
    rho: float,
    t_decision_utc: datetime,
    max_input: datetime | None,
    n_matches: int,
    weight_sum: float,
    team_matches: tuple[int, ...],
    objective: float | None,
    status: FitStatus,
    iterations: int,
    future_excluded: int,
    config: DCConfig,
    flags: tuple[QualityFlag, ...],
) -> DCFit:
    return DCFit(
        competition_id=competition_id,
        teams=teams,
        attack=_readonly(attack),
        defence=_readonly(defence),
        intercept=float(intercept),
        home_advantage=float(home_advantage),
        rho=float(rho),
        t_decision_utc=t_decision_utc,
        max_input_effective_ts_utc=max_input,
        n_matches=n_matches,
        weight_sum=float(weight_sum),
        team_matches=team_matches,
        objective=None if objective is None else float(objective),
        status=status,
        iterations=iterations,
        future_excluded=future_excluded,
        config=config,
        flags=flags,
        _index={team: i for i, team in enumerate(teams)},
    )


# --------------------------------------------------------------------------- dados de ajuste


@dataclass(frozen=True, slots=True)
class _Data:
    home: NDArray[np.int64]
    away: NDArray[np.int64]
    x: NDArray[np.float64]
    y: NDArray[np.float64]
    w: NDArray[np.float64]
    n_teams: int


def _prepare(
    results: Sequence[MatchResult], t_decision_utc: datetime, config: DCConfig
) -> tuple[_Data, tuple[str, ...], tuple[int, ...]]:
    teams = tuple(sorted({r.home_team_id for r in results} | {r.away_team_id for r in results}))
    index = {team: i for i, team in enumerate(teams)}
    t_us = epoch_microseconds(t_decision_utc)
    days = np.array(
        [(t_us - epoch_microseconds(r.kickoff_utc)) / _MICROS_PER_DAY for r in results],
        dtype=np.float64,
    )
    home = np.array([index[r.home_team_id] for r in results], dtype=np.int64)
    away = np.array([index[r.away_team_id] for r in results], dtype=np.int64)
    counts = np.bincount(home, minlength=len(teams)) + np.bincount(away, minlength=len(teams))
    data = _Data(
        home=home,
        away=away,
        x=np.array([r.home_goals for r in results], dtype=np.float64),
        y=np.array([r.away_goals for r in results], dtype=np.float64),
        w=np.exp(-config.xi_per_day * days),
        n_teams=len(teams),
    )
    return data, teams, tuple(int(c) for c in counts.tolist())


def _prior_parameters(data: _Data) -> tuple[float, float]:
    """``(c, h)`` da solução estável: λ = média ponderada em casa, μ = média fora."""
    weight = float(data.w.sum())
    home_mean = float(np.dot(data.w, data.x)) / weight
    away_mean = float(np.dot(data.w, data.y)) / weight
    if home_mean <= 0.0 and away_mean <= 0.0:
        raise ModelFitError("jogos elegíveis sem golos: médias da liga nulas")
    # Sem golos de um dos lados a razão é indefinida: usa-se a média global (h = 0).
    if home_mean <= 0.0 or away_mean <= 0.0:
        overall = (home_mean + away_mean) / 2.0
        return math.log(overall), 0.0
    return math.log(away_mean), math.log(home_mean / away_mean)


# --------------------------------------------------------------------------- verosimilhança


def _log_tau_and_slope(tau: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """log τ e d(log τ)/dτ, com continuação de Taylor de 2.ª ordem abaixo de ``TAU_FLOOR``."""
    safe = np.maximum(tau, TAU_FLOOR)
    below = tau < TAU_FLOOR
    delta = tau - TAU_FLOOR
    log_tau = np.where(
        below,
        math.log(TAU_FLOOR) + delta / TAU_FLOOR - delta**2 / (2.0 * TAU_FLOOR**2),
        np.log(safe),
    )
    slope = np.where(below, 1.0 / TAU_FLOOR - delta / TAU_FLOOR**2, 1.0 / safe)
    return log_tau, slope


class _Objective:
    """f(θ) e ∇f(θ) com θ = [c, h, ρ, a_1..a_{n−1}, d_1..d_{n−1}]."""

    def __init__(self, data: _Data, ridge: float) -> None:
        self.d = data
        self.ridge = ridge
        self.weight = float(data.w.sum())
        self.m00 = (data.x == 0) & (data.y == 0)
        self.m01 = (data.x == 0) & (data.y == 1)
        self.m10 = (data.x == 1) & (data.y == 0)
        self.m11 = (data.x == 1) & (data.y == 1)

    def unpack(
        self, theta: NDArray[np.float64]
    ) -> tuple[float, float, float, NDArray[np.float64], NDArray[np.float64]]:
        n = self.d.n_teams
        free_a = theta[3 : 3 + n - 1]
        free_d = theta[3 + n - 1 :]
        attack = np.append(free_a, -free_a.sum())
        defence = np.append(free_d, -free_d.sum())
        return float(theta[0]), float(theta[1]), float(theta[2]), attack, defence

    def rates(self, theta: NDArray[np.float64]) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        c, h, _, attack, defence = self.unpack(theta)
        d = self.d
        lam = np.exp(c + h + attack[d.home] - defence[d.away])
        mu = np.exp(c + attack[d.away] - defence[d.home])
        return lam, mu

    def taus(
        self, lam: NDArray[np.float64], mu: NDArray[np.float64], rho: float
    ) -> NDArray[np.float64]:
        tau = np.ones_like(lam)
        tau[self.m00] = 1.0 - lam[self.m00] * mu[self.m00] * rho
        tau[self.m01] = 1.0 + lam[self.m01] * rho
        tau[self.m10] = 1.0 + mu[self.m10] * rho
        tau[self.m11] = 1.0 - rho
        return tau

    def __call__(self, theta: NDArray[np.float64]) -> tuple[float, NDArray[np.float64]]:
        d = self.d
        n = d.n_teams
        _, _, rho, attack, defence = self.unpack(theta)
        lam, mu = self.rates(theta)
        tau = self.taus(lam, mu, rho)
        log_tau, slope = _log_tau_and_slope(tau)
        ll = log_tau + d.x * np.log(lam) - lam + d.y * np.log(mu) - mu
        value = -float(np.dot(d.w, ll)) / self.weight + self.ridge * float(
            np.dot(attack, attack) + np.dot(defence, defence)
        )

        # ∂τ/∂log λ, ∂τ/∂log μ e ∂τ/∂ρ por tipo de placar baixo.
        dtau_lam = np.zeros_like(lam)
        dtau_mu = np.zeros_like(lam)
        dtau_rho = np.zeros_like(lam)
        m = self.m00
        dtau_lam[m] = -lam[m] * mu[m] * rho
        dtau_mu[m] = -lam[m] * mu[m] * rho
        dtau_rho[m] = -lam[m] * mu[m]
        m = self.m01
        dtau_lam[m] = lam[m] * rho
        dtau_rho[m] = lam[m]
        m = self.m10
        dtau_mu[m] = mu[m] * rho
        dtau_rho[m] = mu[m]
        dtau_rho[self.m11] = -1.0

        scale = -d.w / self.weight
        g_lam = scale * (d.x - lam + slope * dtau_lam)
        g_mu = scale * (d.y - mu + slope * dtau_mu)
        g_rho = float(np.dot(scale, slope * dtau_rho))

        g_attack = np.bincount(d.home, weights=g_lam, minlength=n) + np.bincount(
            d.away, weights=g_mu, minlength=n
        )
        g_defence = -np.bincount(d.away, weights=g_lam, minlength=n) - np.bincount(
            d.home, weights=g_mu, minlength=n
        )
        g_attack = g_attack + 2.0 * self.ridge * attack
        g_defence = g_defence + 2.0 * self.ridge * defence
        grad = np.concatenate(
            (
                [float(g_lam.sum() + g_mu.sum()), float(g_lam.sum()), g_rho],
                g_attack[:-1] - g_attack[-1],
                g_defence[:-1] - g_defence[-1],
            )
        )
        return value, grad


def _projected_gradient(
    grad: NDArray[np.float64], theta: NDArray[np.float64], bounds: list[tuple[float, float]]
) -> float:
    """Norma infinita do gradiente projetado (componentes que saem de um limite ativo = 0)."""
    worst = 0.0
    for g, x, (lo, hi) in zip(grad.tolist(), theta.tolist(), bounds, strict=True):
        if (x <= lo + _BOUND_EPS and g > 0.0) or (x >= hi - _BOUND_EPS and g < 0.0):
            continue
        worst = max(worst, abs(g))
    return worst


@dataclass(frozen=True, slots=True)
class _Solved:
    theta: NDArray[np.float64]
    objective: float
    iterations: int
    problems: tuple[str, ...]


def _solve(objective: _Objective, theta0: NDArray[np.float64], config: DCConfig) -> _Solved:
    n = objective.d.n_teams
    sb = config.strength_bound
    bounds = [(-5.0, 5.0), (-2.0, 2.0), config.rho_bounds] + [(-sb, sb)] * (2 * (n - 1))
    problems: list[str] = []
    try:
        res = optimize.minimize(
            objective,
            theta0,
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": config.max_iter, "gtol": 1e-10, "ftol": 1e-15},
        )
    except (ArithmeticError, ValueError, FloatingPointError) as exc:
        return _Solved(theta0, math.inf, 0, (f"otimizador levantou {type(exc).__name__}: {exc}",))
    theta = np.asarray(res.x, dtype=np.float64)
    value, grad = objective(theta)
    if not bool(res.success):
        problems.append(f"otimizador sem sucesso: {res.message}")
    if not (math.isfinite(value) and bool(np.all(np.isfinite(theta)))):
        problems.append("valores não finitos no ótimo")
    pg = _projected_gradient(grad, theta, bounds)
    if not pg <= config.convergence_gtol:
        problems.append(f"gradiente projetado {pg:.3e} > {config.convergence_gtol:.1e}")
    _, _, rho, attack, defence = objective.unpack(theta)
    edge = sb - 1e-6
    if bool(np.any(np.abs(attack) >= edge)) or bool(np.any(np.abs(defence) >= edge)):
        problems.append("força colada ao limite (equipa sem golos marcados ou sofridos?)")
    lam, mu = objective.rates(theta)
    if bool(np.any(objective.taus(lam, mu, rho) <= TAU_FLOOR)):
        problems.append("τ <= ε num jogo observado")
    return _Solved(theta, value, int(res.nit), tuple(problems))


# --------------------------------------------------------------------------- ajuste


@dataclass(frozen=True, slots=True)
class DCFitReport:
    """Ajuste escolhido e os motivos de qualquer fallback (vazio se convergiu)."""

    fit: DCFit
    problems: tuple[str, ...]


def fit_dixon_coles(
    results: Sequence[MatchResult],
    *,
    t_decision_utc: datetime,
    config: DCConfig | None = None,
    previous: DCFit | None = None,
) -> DCFitReport:
    """Ajusta o Dixon-Coles com os resultados conhecidos em ``t_decision_utc``.

    Levanta ``ValueError`` com competições misturadas ou ``match_id`` repetidos,
    :class:`CausalityViolationError` se ``previous`` for de um instante posterior e
    :class:`ModelFitError` sem jogos elegíveis.
    """
    cfg = config or DCConfig()
    t_dec = ensure_utc(t_decision_utc, field="t_decision_utc")
    if previous is not None and previous.t_decision_utc > t_dec:
        raise CausalityViolationError(
            "ajuste anterior com informação posterior a t_decision_utc (look-ahead)"
        )
    competitions = {r.competition_id for r in results}
    if len(competitions) > 1:
        raise ValueError(f"um ajuste por competição; recebido {sorted(competitions)}")
    ids = [r.match_id for r in results]
    if len(set(ids)) != len(ids):
        raise ValueError("match_id repetido nos resultados")
    eligible = filter_asof(results, t_decision_utc=t_dec, effective_ts=lambda r: r.effective_ts_utc)
    rows = eligible.records
    if not rows:
        raise ModelFitError("sem resultados elegíveis em t_decision_utc")
    competition = rows[0].competition_id
    data, teams, counts = _prepare(rows, t_dec, cfg)
    c0, h0 = _prior_parameters(data)
    # Flags do ajuste são da liga; equipas com pouco histórico vêm de ``thin_teams()``.
    base_flags = list(eligible.flags)

    def prior(status_flags: Sequence[QualityFlag]) -> DCFit:
        zeros = np.zeros(len(teams), dtype=np.float64)
        return _make_fit(
            competition_id=competition,
            teams=teams,
            attack=zeros,
            defence=zeros,
            intercept=c0,
            home_advantage=h0,
            rho=0.0,
            t_decision_utc=t_dec,
            max_input=eligible.max_effective_ts_utc,
            n_matches=len(rows),
            weight_sum=float(data.w.sum()),
            team_matches=counts,
            objective=None,
            status=FitStatus.FALLBACK_PRIOR,
            iterations=0,
            future_excluded=eligible.future_excluded,
            config=cfg,
            flags=_flags(base_flags, status_flags, (QualityFlag.MODEL_FALLBACK_PRIOR,)),
        )

    if len(rows) < cfg.min_matches or len(teams) < 2:
        reason = f"{len(rows)} jogos elegíveis < min_matches={cfg.min_matches}"
        return DCFitReport(prior((QualityFlag.INSUFFICIENT_HISTORY,)), (reason,))

    objective = _Objective(data, cfg.ridge)
    theta0 = np.concatenate(([c0, h0, 0.0], np.zeros(2 * (len(teams) - 1))))
    solved = _solve(objective, theta0, cfg)
    if not solved.problems:
        c, h, rho, attack, defence = objective.unpack(solved.theta)
        fit = _make_fit(
            competition_id=competition,
            teams=teams,
            attack=attack,
            defence=defence,
            intercept=c,
            home_advantage=h,
            rho=rho,
            t_decision_utc=t_dec,
            max_input=eligible.max_effective_ts_utc,
            n_matches=len(rows),
            weight_sum=objective.weight,
            team_matches=counts,
            objective=solved.objective,
            status=FitStatus.FITTED,
            iterations=solved.iterations,
            future_excluded=eligible.future_excluded,
            config=cfg,
            flags=_flags(base_flags),
        )
        return DCFitReport(fit, ())

    if previous is not None and previous.converged and previous.competition_id == competition:
        fallback = _make_fit(
            competition_id=previous.competition_id,
            teams=previous.teams,
            attack=previous.attack,
            defence=previous.defence,
            intercept=previous.intercept,
            home_advantage=previous.home_advantage,
            rho=previous.rho,
            # A informação do ajuste continua a ser a de ``previous`` (as-of mais antigo).
            t_decision_utc=previous.t_decision_utc,
            max_input=previous.max_input_effective_ts_utc,
            n_matches=previous.n_matches,
            weight_sum=previous.weight_sum,
            team_matches=previous.team_matches,
            objective=previous.objective,
            status=FitStatus.FALLBACK_PREVIOUS,
            iterations=previous.iterations,
            future_excluded=eligible.future_excluded,
            config=previous.config,
            flags=_flags(
                previous.flags,
                eligible.flags,
                (QualityFlag.MODEL_NOT_CONVERGED, QualityFlag.MODEL_FALLBACK_PREVIOUS),
            ),
        )
        return DCFitReport(fallback, solved.problems)
    return DCFitReport(prior((QualityFlag.MODEL_NOT_CONVERGED,)), solved.problems)


# --------------------------------------------------------------------------- matriz de placares


def _check_rate(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ModelFitError(f"{name} tem de ser real, recebido {value!r}")
    rate = float(value)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ModelFitError(f"{name} tem de ser finito e > 0, recebido {value!r}")
    return rate


def poisson_pmf(rate: float, max_goals: int) -> list[float]:
    """Pois(k; rate), k = 0..max_goals, pela recorrência p_k = p_{k−1}·rate/k (como no JS)."""
    lam = _check_rate(rate, "rate")
    out = [math.exp(-lam)]
    for k in range(1, max_goals + 1):
        out.append(out[-1] * lam / k)
    return out


def _tail(pmf: list[float]) -> float:
    total = 0.0
    for p in pmf:
        total += p
    return 1.0 - total


@dataclass(frozen=True, slots=True, eq=False)
class ScoreMatrix:
    """P(casa = i, fora = j), i, j = 0..max_goals; só-de-leitura, não negativa e soma 1."""

    probabilities: NDArray[np.float64]
    lambda_home: float
    lambda_away: float
    rho: float
    max_goals: int
    tail_mass: float
    flags: tuple[QualityFlag, ...]


def grid_size(lambda_home: float, lambda_away: float, tail_tolerance: float) -> int:
    """Menor grelha (>= 10 golos) com as duas caudas de Poisson <= tolerância (máx. 30)."""
    lam = _check_rate(lambda_home, "lambda_home")
    mu = _check_rate(lambda_away, "lambda_away")
    for goals in range(MIN_GRID_GOALS, MAX_GRID_GOALS + 1):
        if (
            _tail(poisson_pmf(lam, goals)) <= tail_tolerance
            and _tail(poisson_pmf(mu, goals)) <= tail_tolerance
        ):
            return goals
    return MAX_GRID_GOALS


def score_matrix(
    lambda_home: float,
    lambda_away: float,
    rho: float,
    *,
    max_goals: int | None = None,
    tail_tolerance: float = DEFAULT_TAIL_TOLERANCE,
) -> ScoreMatrix:
    """Matriz de Dixon-Coles. Grelha adaptativa por omissão; ``SCORE_TAIL_TRUNCATED`` se a
    massa fora da grelha exceder ``tail_tolerance``. τ ≤ 0 levanta :class:`ModelFitError`."""
    lam = _check_rate(lambda_home, "lambda_home")
    mu = _check_rate(lambda_away, "lambda_away")
    if isinstance(rho, bool) or not isinstance(rho, int | float) or not math.isfinite(rho):
        raise ModelFitError(f"rho tem de ser real finito, recebido {rho!r}")
    if not (math.isfinite(tail_tolerance) and 0.0 < tail_tolerance < 1.0):
        raise ValueError(f"tail_tolerance fora de (0, 1): {tail_tolerance}")
    r = float(rho)
    taus = (1.0 - lam * mu * r, 1.0 + lam * r, 1.0 + mu * r, 1.0 - r)
    if min(taus) <= 0.0:
        raise ModelFitError(f"τ <= 0 com λ={lam}, μ={mu}, ρ={r}: matriz inválida")
    goals = grid_size(lam, mu, tail_tolerance) if max_goals is None else max_goals
    if isinstance(goals, bool) or not isinstance(goals, int) or not 1 <= goals <= MAX_GRID_GOALS:
        raise ValueError(f"max_goals tem de ser inteiro em [1, {MAX_GRID_GOALS}], recebido {goals}")
    px = poisson_pmf(lam, goals)
    py = poisson_pmf(mu, goals)
    rows = [[px[i] * py[j] for j in range(goals + 1)] for i in range(goals + 1)]
    rows[0][0] *= taus[0]
    rows[0][1] *= taus[1]
    rows[1][0] *= taus[2]
    rows[1][1] *= taus[3]
    total = 0.0
    for row in rows:
        for value in row:
            total += value
    tail = 1.0 - total
    matrix = np.array([[value / total for value in row] for row in rows], dtype=np.float64)
    check = math.fsum(matrix.ravel().tolist())
    if not (abs(check - 1.0) <= MATRIX_SUM_TOLERANCE and bool(np.all(matrix >= 0.0))):
        raise ModelFitError(f"matriz de placares mal formada (soma {check!r})")
    flags = (QualityFlag.SCORE_TAIL_TRUNCATED,) if tail > tail_tolerance else ()
    return ScoreMatrix(
        probabilities=_readonly(matrix),
        lambda_home=lam,
        lambda_away=mu,
        rho=r,
        max_goals=goals,
        tail_mass=tail,
        flags=flags,
    )


# --------------------------------------------------------------------------- previsão


@dataclass(frozen=True, slots=True, eq=False)
class MatchPrediction:
    """Previsão de um jogo: intensidades, matriz e flags (ajuste + equipas + matriz)."""

    home_team_id: str
    away_team_id: str
    kickoff_utc: datetime
    t_decision_utc: datetime
    fit_t_decision_utc: datetime
    model_version: str
    matrix: ScoreMatrix
    flags: tuple[QualityFlag, ...]
    # (λ, μ) do ajuste antes dos multiplicadores de contexto (iguais aos finais sem contexto).
    base_lambdas: tuple[float, float] | None = None

    @property
    def lambda_home(self) -> float:
        return self.matrix.lambda_home

    @property
    def lambda_away(self) -> float:
        return self.matrix.lambda_away


def expected_goals(fit: DCFit, home_team_id: str, away_team_id: str) -> tuple[float, float, bool]:
    """``(λ, μ, completo)``; equipa desconhecida entra com forças nulas (``completo`` falso)."""
    if home_team_id == away_team_id:
        raise ValueError(f"casa e fora iguais: {home_team_id!r}")
    hi = fit.team_index(home_team_id)
    ai = fit.team_index(away_team_id)
    a_h = 0.0 if hi is None else float(fit.attack[hi])
    d_h = 0.0 if hi is None else float(fit.defence[hi])
    a_a = 0.0 if ai is None else float(fit.attack[ai])
    d_a = 0.0 if ai is None else float(fit.defence[ai])
    lam = math.exp(fit.intercept + fit.home_advantage + a_h - d_a)
    mu = math.exp(fit.intercept + a_a - d_h)
    return lam, mu, hi is not None and ai is not None


RHO_FEASIBLE_SHRINK: Final = 0.99


def feasible_rho(rho: float, lambda_home: float, lambda_away: float) -> tuple[float, bool]:
    """``(ρ', projetado)``: ρ limitado a ``0,99 ×`` o intervalo em que os quatro τ são > 0,
    ``max(−1/λ, −1/μ) < ρ < min(1/(λμ), 1)`` (logo τ ≥ 0,01 em todas as células)."""
    lam = _check_rate(lambda_home, "lambda_home")
    mu = _check_rate(lambda_away, "lambda_away")
    low = RHO_FEASIBLE_SHRINK * max(-1.0 / lam, -1.0 / mu)
    high = RHO_FEASIBLE_SHRINK * min(1.0 / (lam * mu), 1.0)
    clipped = min(max(rho, low), high)
    return clipped, clipped != rho


def predict_match(
    fit: DCFit,
    home_team_id: str,
    away_team_id: str,
    *,
    kickoff_utc: datetime,
    t_decision_utc: datetime,
    tail_tolerance: float = DEFAULT_TAIL_TOLERANCE,
    lambda_multipliers: tuple[float, float] = (1.0, 1.0),
) -> MatchPrediction:
    """Previsão causal: exige ``fit.t_decision_utc <= t_decision_utc < kickoff_utc``.

    ``lambda_multipliers`` (contexto: fadiga, viagem, ausências) multiplica ``(λ, μ)`` do ajuste
    antes da grelha; as bases ficam em ``base_lambdas``. O ρ do ajuste só garante τ > 0 nos
    jogos do treino; se o (λ, μ) deste jogo o tornar inválido, é projetado com
    :func:`feasible_rho` e marcado ``RHO_CLAMPED`` (nunca falha)."""
    require_decision_window(
        effective_ts_utc=fit.t_decision_utc, t_decision_utc=t_decision_utc, kickoff_utc=kickoff_utc
    )
    for factor in lambda_multipliers:
        if isinstance(factor, bool) or not math.isfinite(factor) or factor <= 0.0:
            raise ValueError(f"multiplicador de λ tem de ser finito e > 0, recebido {factor!r}")
    base_lam, base_mu, complete = expected_goals(fit, home_team_id, away_team_id)
    lam, mu = base_lam * lambda_multipliers[0], base_mu * lambda_multipliers[1]
    rho, clamped = feasible_rho(fit.rho, lam, mu)
    matrix = score_matrix(lam, mu, rho, tail_tolerance=tail_tolerance)
    thin = set(fit.thin_teams())
    team_flags: list[QualityFlag] = []
    if not complete or home_team_id in thin or away_team_id in thin:
        team_flags.append(QualityFlag.INSUFFICIENT_HISTORY)
    if clamped:
        team_flags.append(QualityFlag.RHO_CLAMPED)
    return MatchPrediction(
        home_team_id=home_team_id,
        away_team_id=away_team_id,
        kickoff_utc=ensure_utc(kickoff_utc, field="kickoff_utc"),
        t_decision_utc=ensure_utc(t_decision_utc, field="t_decision_utc"),
        fit_t_decision_utc=fit.t_decision_utc,
        model_version=fit.model_version,
        matrix=matrix,
        flags=_flags(fit.flags, team_flags, matrix.flags),
        base_lambdas=(base_lam, base_mu),
    )


# --------------------------------------------------------------------------- mercados


@dataclass(frozen=True, slots=True)
class SelectionProbabilities:
    """Os cinco resultados de uma seleção (somam 1) e a probabilidade sem push ``q``."""

    win: float
    half_win: float
    void: float
    half_loss: float
    loss: float

    @property
    def winning_share(self) -> float:
        return self.win + self.half_win / 2.0

    @property
    def losing_share(self) -> float:
        return self.loss + self.half_loss / 2.0


@dataclass(frozen=True, slots=True)
class MarketProbabilities:
    """Probabilidades de um mercado derivadas da matriz, na ordem canónica de ``OUTCOMES``.

    ``probabilities`` soma 1 e é a forma comparável com ``p_market_fair`` (para 1X2 são as
    probabilidades dos três resultados; para duas vias, ``q`` sem push).
    """

    market: MarketKey
    selections: tuple[SelectionProbabilities, ...]
    probabilities: tuple[float, ...]


def _distributions(matrix: NDArray[np.float64]) -> tuple[list[float], list[float]]:
    """Totais T[k] (k = 0..2G) e diferenças D[m + G] (m = −G..G), somas por ``i`` crescente."""
    size = matrix.shape[0]
    goals = size - 1
    totals = [0.0] * (2 * goals + 1)
    diffs = [0.0] * (2 * goals + 1)
    values = matrix.tolist()
    for i in range(size):
        row = values[i]
        for j in range(size):
            totals[i + j] += row[j]
            diffs[i - j + goals] += row[j]
    return totals, diffs


def _legs(line: float) -> tuple[float, ...]:
    quarters = round(line * 4.0)
    if abs(line * 4.0 - quarters) > 1e-9:
        raise ValueError(f"linha {line} não é múltiplo de 0,25")
    if quarters % 2 == 0:
        return (quarters / 4.0,)
    return ((quarters - 1) / 4.0, (quarters + 1) / 4.0)


def _sign(value: float) -> int:
    return 1 if value > 0.0 else (-1 if value < 0.0 else 0)


def _two_way(
    support: Sequence[int], masses: Sequence[float], legs: tuple[float, ...], over: bool
) -> SelectionProbabilities:
    """Seleção 0 de um mercado de duas vias. ``over``: margem = valor − perna (O/U);
    caso contrário margem = valor + perna (AH casa, valor = golos casa − golos fora)."""
    win = half_win = void = half_loss = loss = 0.0
    for value, mass in zip(support, masses, strict=True):
        signs = sorted(_sign(value - leg if over else value + leg) for leg in legs)
        if len(signs) == 1:
            kind = signs[0]
            if kind > 0:
                win += mass
            elif kind < 0:
                loss += mass
            else:
                void += mass
        elif signs == [1, 1]:
            win += mass
        elif signs == [0, 1]:
            half_win += mass
        elif signs == [-1, 0]:
            half_loss += mass
        elif signs == [-1, -1]:
            loss += mass
        else:
            raise ModelFitError(f"pernas incoerentes {signs} na linha {legs}")
    return SelectionProbabilities(win, half_win, void, half_loss, loss)


def _mirror(s: SelectionProbabilities) -> SelectionProbabilities:
    return SelectionProbabilities(s.loss, s.half_loss, s.void, s.half_win, s.win)


def market_probabilities(matrix: ScoreMatrix, market: MarketKey) -> MarketProbabilities:
    """Probabilidades de ``market`` a partir da matriz de placares (1X2, O/U, AH; DNB = AH 0)."""
    probs = matrix.probabilities
    goals = probs.shape[0] - 1
    totals, diffs = _distributions(probs)
    if market.kind is MarketKind.ONE_X_TWO:
        home = draw = away = 0.0
        for m in range(-goals, goals + 1):
            mass = diffs[m + goals]
            if m > 0:
                home += mass
            elif m == 0:
                draw += mass
            else:
                away += mass
        selections = tuple(
            SelectionProbabilities(p, 0.0, 0.0, 0.0, 1.0 - p) for p in (home, draw, away)
        )
        return MarketProbabilities(market, selections, (home, draw, away))
    line = market.line
    if line is None:  # garantido por MarketKey; mantido para o verificador de tipos
        raise ValueError(f"{market.kind.value} exige linha")
    legs = _legs(line)
    if market.kind is MarketKind.OVER_UNDER:
        first = _two_way(range(2 * goals + 1), totals, legs, over=True)
    else:
        first = _two_way(range(-goals, goals + 1), diffs, legs, over=False)
    a = first.winning_share
    b = first.losing_share
    if not a + b > 0.0:
        raise ModelFitError(f"{market.kind.value} {line}: sem massa fora do push")
    q = (a / (a + b), b / (a + b))
    return MarketProbabilities(market, (first, _mirror(first)), q)
