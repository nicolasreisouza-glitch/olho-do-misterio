"""Contratos de dados imutáveis (pydantic v2, ``extra="forbid"``), partilhados por todas as camadas.

Dois níveis:

* **Registos de fonte** (``Source*Record``): o que um adaptador extraiu, ainda com nomes/ids
  nativos da fonte (``*_alias``). Só a camada ``normalization_alignment`` os converte.
* **Registos canónicos** (``MatchFixture``, ``OddsQuote``, ``ProbabilityQuote``,
  ``DecisionRecord``, ``ExecutionRecord``, ``ClosingRecord``) e o contrato de alimentação da
  Mesa ``MesaFeed`` (``mesa-feed/1`` e ``mesa-feed/2``, que acrescenta o modelo por jogo e a
  auditoria do blend modelo/mercado por mercado).

Odds de um mercado vêm sempre na ordem canónica de :data:`OUTCOMES`. As linhas de Asian
Handicap seguem a convenção "handicap aplicado à equipa da casa"; as de Over/Under são o total
de golos. Flags são guardadas como tuplo ordenado e sem repetições (JSON determinístico).
"""

from __future__ import annotations

import math
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Final, Literal

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    Strict,
    StringConstraints,
    field_validator,
    model_validator,
)

from evquant.core_contracts.errors import CausalityViolationError
from evquant.core_contracts.numeric import logarithmic_pool
from evquant.core_contracts.quality import QualityFlag
from evquant.core_contracts.timeutils import (
    UtcDatetime,
    require_closing_window,
    timestamps_consistent,
)

SCHEMA_VERSION: Final = "evquant/1"
MESA_FEED_VERSION: Final = "mesa-feed/1"
MESA_FEED_VERSION_2: Final = "mesa-feed/2"
MESA_FEED_VERSIONS: Final = (MESA_FEED_VERSION, MESA_FEED_VERSION_2)
BLEND_POOL_TOLERANCE: Final = 1e-12
PROBABILITY_SUM_TOLERANCE: Final = 1e-9
EV_TOLERANCE: Final = 1e-12


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", validate_default=True)


def _sorted_flags(flags: tuple[QualityFlag, ...]) -> tuple[QualityFlag, ...]:
    return tuple(sorted(set(flags), key=lambda f: f.value))


NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
# Strict: um número em texto ("2.5") ou um booleano (true == 1.0) não passam por odd ou
# probabilidade — num ficheiro importado isso esconde colunas trocadas. Inteiros continuam aceites.
DecimalOdds = Annotated[float, Strict(), Field(gt=1.0, allow_inf_nan=False)]
OpenProbability = Annotated[float, Strict(), Field(gt=0.0, lt=1.0, allow_inf_nan=False)]
StrictLine = Annotated[float, Strict()]
Flags = Annotated[tuple[QualityFlag, ...], AfterValidator(_sorted_flags)]
ConfigHash = Annotated[str, StringConstraints(pattern=r"^sha256:[0-9a-f]{64}$")]


# --------------------------------------------------------------------------- mercados


class MarketKind(StrEnum):
    ONE_X_TWO = "1X2"
    OVER_UNDER = "OU"
    ASIAN_HANDICAP = "AH"


OUTCOMES: Final[dict[MarketKind, tuple[str, ...]]] = {
    MarketKind.ONE_X_TWO: ("home", "draw", "away"),
    MarketKind.OVER_UNDER: ("over", "under"),
    MarketKind.ASIAN_HANDICAP: ("home", "away"),
}


def is_quarter_line(line: float | None) -> bool:
    """Linha x.25/x.75 (dividida em duas meias apostas): Kelly binário é só aproximado."""
    if line is None:
        return False
    quarters = round(line * 4.0)
    return abs(line * 4.0 - quarters) <= 1e-9 and quarters % 2 != 0


def _is_quarter_multiple(line: float) -> bool:
    scaled = line * 4.0
    return abs(scaled - round(scaled)) <= 1e-9


def line_error(kind: MarketKind, line: float | None) -> str | None:
    """Descrição do problema com a linha do mercado, ou ``None`` se for válida."""
    if kind is MarketKind.ONE_X_TWO:
        return None if line is None else "1X2 não tem linha"
    if line is None:
        return f"{kind.value} exige linha"
    if not math.isfinite(line) or not _is_quarter_multiple(line):
        return f"linha {line} não é múltiplo finito de 0,25"
    if kind is MarketKind.OVER_UNDER and line <= 0.0:
        return f"linha de golos tem de ser > 0, recebido {line}"
    return None


class MarketKey(_Frozen):
    """Mercado + linha. ``line`` é ``None`` no 1X2."""

    kind: MarketKind
    line: float | None = None

    @field_validator("line")
    @classmethod
    def _no_negative_zero(cls, line: float | None) -> float | None:
        return 0.0 if line == 0.0 else line  # -0.0 -> 0.0 (AH 0)

    @model_validator(mode="after")
    def _check_line(self) -> MarketKey:
        problem = line_error(self.kind, self.line)
        if problem is not None:
            raise ValueError(problem)
        return self

    @property
    def outcomes(self) -> tuple[str, ...]:
        return OUTCOMES[self.kind]


def _check_odds_length(market: MarketKey, odds: tuple[float, ...], what: str) -> None:
    if len(odds) != len(market.outcomes):
        raise ValueError(
            f"{what}: {len(odds)} odds para {len(market.outcomes)} resultados ({market.kind})"
        )


def _check_timestamps(
    source_ts_utc: datetime | None,
    fetched_at_utc: datetime,
    effective_ts_utc: datetime,
    flags: tuple[QualityFlag, ...],
) -> None:
    problem = timestamps_consistent(
        source_ts_utc=source_ts_utc,
        fetched_at_utc=fetched_at_utc,
        effective_ts_utc=effective_ts_utc,
        flags=flags,
    )
    if problem is not None:
        raise ValueError(problem)


def _check_distribution(name: str, probabilities: tuple[float, ...], size: int) -> None:
    if len(probabilities) != size:
        raise ValueError(f"{name}: {len(probabilities)} probabilidades para {size} resultados")
    total = math.fsum(probabilities)
    if abs(total - 1.0) > PROBABILITY_SUM_TOLERANCE:
        raise ValueError(f"{name}: soma {total!r} fora de 1 ± {PROBABILITY_SUM_TOLERANCE}")


class ProbabilitySource(StrEnum):
    MODEL = "model"
    MARKET_FAIR = "market_fair"


DevigMethodName = Literal["shin", "power", "multiplicative"]


def _check_probability_fields(
    *,
    size: int,
    p_market_fair: tuple[float, ...],
    p_model: tuple[float, ...] | None,
    model_version: str | None,
    p_used: tuple[float, ...],
    p_source: ProbabilitySource,
    flags: tuple[QualityFlag, ...],
) -> None:
    _check_distribution("p_market_fair", p_market_fair, size)
    _check_distribution("p_used", p_used, size)
    if p_model is None:
        if p_source is not ProbabilitySource.MARKET_FAIR:
            raise ValueError("sem p_model, p_source tem de ser market_fair")
        if QualityFlag.MODEL_MISSING not in flags:
            raise ValueError(
                "sem p_model, a flag MODEL_MISSING é obrigatória (fail-open explícito)"
            )
        if model_version is not None:
            raise ValueError("model_version sem p_model")
    else:
        _check_distribution("p_model", p_model, size)
        if model_version is None:
            raise ValueError("p_model exige model_version")
        if QualityFlag.MODEL_MISSING in flags:
            raise ValueError("MODEL_MISSING com p_model presente")
    expected = p_model if p_source is ProbabilitySource.MODEL else p_market_fair
    if expected is None or p_used != expected:
        raise ValueError(f"p_used tem de ser exatamente a probabilidade de p_source={p_source}")


# --------------------------------------------------------------------------- registos de fonte


class SourceFixtureRecord(_Frozen):
    """Jogo tal como a fonte o descreve (aliases nativos, ainda não canónicos)."""

    source: NonEmptyStr
    source_event_id: NonEmptyStr | None = None
    competition_alias: NonEmptyStr
    home_alias: NonEmptyStr
    away_alias: NonEmptyStr
    kickoff_utc: UtcDatetime

    @model_validator(mode="after")
    def _distinct_teams(self) -> SourceFixtureRecord:
        if self.home_alias == self.away_alias:
            raise ValueError(f"casa e fora iguais: {self.home_alias!r}")
        return self


class SourceOddsRecord(_Frozen):
    """Cotação de uma casa para um mercado, como a fonte a publicou."""

    fixture: SourceFixtureRecord
    market: MarketKey
    book_alias: NonEmptyStr
    odds: tuple[DecimalOdds, ...]
    source_ts_utc: UtcDatetime | None
    fetched_at_utc: UtcDatetime
    effective_ts_utc: UtcDatetime
    is_closing: bool = False
    flags: Flags = ()

    @model_validator(mode="after")
    def _check(self) -> SourceOddsRecord:
        _check_odds_length(self.market, self.odds, "SourceOddsRecord")
        _check_timestamps(
            self.source_ts_utc, self.fetched_at_utc, self.effective_ts_utc, self.flags
        )
        if self.is_closing:
            require_closing_window(
                closing_ts_utc=self.effective_ts_utc, kickoff_utc=self.fixture.kickoff_utc
            )
        return self


class SourceResultRecord(_Frozen):
    """Resultado final (golos em tempo regulamentar) publicado por uma fonte."""

    fixture: SourceFixtureRecord
    home_goals: Annotated[int, Field(ge=0)]
    away_goals: Annotated[int, Field(ge=0)]
    fetched_at_utc: UtcDatetime
    effective_ts_utc: UtcDatetime
    flags: Flags = ()

    @model_validator(mode="after")
    def _after_kickoff(self) -> SourceResultRecord:
        if self.effective_ts_utc <= self.fixture.kickoff_utc:
            raise CausalityViolationError("resultado disponível antes do kickoff (look-ahead)")
        return self


class ContextKind(StrEnum):
    LINEUP = "lineup"
    INJURY = "injury"
    SUSPENSION = "suspension"


class SourceContextRecord(_Frozen):
    """Observação de contexto (onze inicial, lesão, castigo) com os seus timestamps."""

    fixture: SourceFixtureRecord
    kind: ContextKind
    team_alias: NonEmptyStr
    player_alias: NonEmptyStr
    detail: str | None = None
    source_ts_utc: UtcDatetime | None
    fetched_at_utc: UtcDatetime
    effective_ts_utc: UtcDatetime
    flags: Flags = ()

    @model_validator(mode="after")
    def _check(self) -> SourceContextRecord:
        _check_timestamps(
            self.source_ts_utc, self.fetched_at_utc, self.effective_ts_utc, self.flags
        )
        return self


# --------------------------------------------------------------------------- canónicos


class MatchFixture(_Frozen):
    """Jogo canónico."""

    match_id: NonEmptyStr
    competition_id: NonEmptyStr
    home_team_id: NonEmptyStr
    away_team_id: NonEmptyStr
    kickoff_utc: UtcDatetime

    @model_validator(mode="after")
    def _distinct_teams(self) -> MatchFixture:
        if self.home_team_id == self.away_team_id:
            raise ValueError(f"casa e fora iguais: {self.home_team_id!r}")
        return self


class MatchResult(_Frozen):
    """Resultado final canónico (golos em tempo regulamentar), entrada dos modelos de golos.

    ``effective_ts_utc`` é o instante em que o resultado ficou conhecido (estritamente depois do
    kickoff): é ele, e não o kickoff, que decide se o jogo pode entrar num ajuste as-of.
    """

    match_id: NonEmptyStr
    competition_id: NonEmptyStr
    home_team_id: NonEmptyStr
    away_team_id: NonEmptyStr
    kickoff_utc: UtcDatetime
    effective_ts_utc: UtcDatetime
    home_goals: Annotated[int, Strict(), Field(ge=0)]
    away_goals: Annotated[int, Strict(), Field(ge=0)]
    flags: Flags = ()

    @model_validator(mode="after")
    def _check(self) -> MatchResult:
        if self.home_team_id == self.away_team_id:
            raise ValueError(f"casa e fora iguais: {self.home_team_id!r}")
        if self.effective_ts_utc <= self.kickoff_utc:
            raise CausalityViolationError(
                f"{self.match_id}: resultado conhecido antes do kickoff (look-ahead)"
            )
        return self


NonNegativeMetric = Annotated[float, Strict(), Field(ge=0.0, allow_inf_nan=False)]


class TeamMatchXg(_Frozen):
    """Métricas de golos esperados de uma equipa num jogo já disputado.

    ``npxg_*`` exclui penáltis; ``xgot_*`` é o xG pós-remate (só remates à baliza). Qualquer
    métrica pode faltar (``None``): a camada de modelo degrada com ``XG_MISSING``/``XGOT_MISSING``
    em vez de inventar. ``effective_ts_utc`` (quando a métrica ficou disponível) tem de ser
    posterior ao kickoff.
    """

    match_id: NonEmptyStr
    team_id: NonEmptyStr
    opponent_id: NonEmptyStr
    is_home: bool
    kickoff_utc: UtcDatetime
    effective_ts_utc: UtcDatetime
    source: NonEmptyStr
    npxg_for: NonNegativeMetric | None = None
    npxg_against: NonNegativeMetric | None = None
    xgot_for: NonNegativeMetric | None = None
    xgot_against: NonNegativeMetric | None = None
    flags: Flags = ()

    @model_validator(mode="after")
    def _check(self) -> TeamMatchXg:
        if self.team_id == self.opponent_id:
            raise ValueError(f"equipa e adversário iguais: {self.team_id!r}")
        if self.effective_ts_utc <= self.kickoff_utc:
            raise CausalityViolationError(
                f"{self.match_id}/{self.team_id}: métricas disponíveis antes do kickoff"
            )
        return self


class OddsQuote(_Frozen):
    """Cotação canónica, pronta para o join as-of.

    ``source_priority`` desempata registos com o mesmo ``effective_ts_utc``: a ordenação é
    ascendente e o join escolhe o último, logo vence a prioridade numericamente maior.
    """

    match_id: NonEmptyStr
    kickoff_utc: UtcDatetime
    market: MarketKey
    book_id: NonEmptyStr
    odds: tuple[DecimalOdds, ...]
    source: NonEmptyStr
    source_priority: Annotated[int, Field(ge=0)]
    ingestion_seq_id: Annotated[int, Field(ge=1)]
    source_ts_utc: UtcDatetime | None
    fetched_at_utc: UtcDatetime
    effective_ts_utc: UtcDatetime
    is_closing: bool = False
    flags: Flags = ()

    @model_validator(mode="after")
    def _check(self) -> OddsQuote:
        _check_odds_length(self.market, self.odds, "OddsQuote")
        _check_timestamps(
            self.source_ts_utc, self.fetched_at_utc, self.effective_ts_utc, self.flags
        )
        if self.is_closing:
            require_closing_window(
                closing_ts_utc=self.effective_ts_utc, kickoff_utc=self.kickoff_utc
            )
        return self


class ProbabilityQuote(_Frozen):
    """Probabilidades de um mercado num instante de decisão.

    ``p_market_fair`` vem do de-vig da referência sharp; ``p_model`` do modelo (ou ``None``);
    ``p_used`` é exatamente uma das duas, indicada por ``p_source``.
    """

    match_id: NonEmptyStr
    market: MarketKey
    t_decision_utc: UtcDatetime
    kickoff_utc: UtcDatetime
    devig_method: DevigMethodName
    p_market_fair: tuple[OpenProbability, ...]
    p_model: tuple[OpenProbability, ...] | None = None
    model_version: NonEmptyStr | None = None
    p_used: tuple[OpenProbability, ...]
    p_source: ProbabilitySource
    flags: Flags = ()

    @model_validator(mode="after")
    def _check(self) -> ProbabilityQuote:
        if self.t_decision_utc >= self.kickoff_utc:
            raise CausalityViolationError("t_decision_utc tem de ser anterior ao kickoff_utc")
        _check_probability_fields(
            size=len(self.market.outcomes),
            p_market_fair=self.p_market_fair,
            p_model=self.p_model,
            model_version=self.model_version,
            p_used=self.p_used,
            p_source=self.p_source,
            flags=self.flags,
        )
        return self


class DecisionRecord(_Frozen):
    """Decisão auditável e reproduzível (replay) de emitir ou não um sinal."""

    decision_id: NonEmptyStr
    schema_version: Literal["evquant/1"] = SCHEMA_VERSION
    model_version: NonEmptyStr
    config_hash: ConfigHash
    t_decision_utc: UtcDatetime
    kickoff_utc: UtcDatetime
    match_id: NonEmptyStr
    market: MarketKey
    outcome_index: Annotated[int, Field(ge=0)]
    book_id: NonEmptyStr
    odds_offered: DecimalOdds
    probability: ProbabilityQuote
    ev: Annotated[float, Field(allow_inf_nan=False)]
    stake_pct: Annotated[float, Field(ge=0.0, le=1.0, allow_inf_nan=False)]
    input_snapshot_ids: tuple[Annotated[int, Field(ge=1)], ...]
    max_input_effective_ts_utc: UtcDatetime
    flags: Flags = ()

    @model_validator(mode="after")
    def _check(self) -> DecisionRecord:
        p = self.probability
        if (p.match_id, p.market, p.t_decision_utc, p.kickoff_utc) != (
            self.match_id,
            self.market,
            self.t_decision_utc,
            self.kickoff_utc,
        ):
            raise ValueError("probability não corresponde a match/market/t_decision/kickoff")
        if self.outcome_index >= len(self.market.outcomes):
            raise ValueError(f"outcome_index {self.outcome_index} fora do mercado {self.market}")
        expected_ev = p.p_used[self.outcome_index] * self.odds_offered - 1.0
        if abs(self.ev - expected_ev) > EV_TOLERANCE:
            raise ValueError(f"ev {self.ev!r} != p_used·odd − 1 = {expected_ev!r}")
        ids = self.input_snapshot_ids
        if not ids or list(ids) != sorted(set(ids)):
            raise ValueError("input_snapshot_ids tem de ser não vazio, ordenado e sem repetições")
        if self.max_input_effective_ts_utc > self.t_decision_utc:
            raise CausalityViolationError(
                "look-ahead: um input tem effective_ts_utc posterior a t_decision_utc"
            )
        return self


class ExecutionRecord(_Frozen):
    """Aposta efetivamente registada/executada."""

    execution_id: NonEmptyStr
    decision_id: NonEmptyStr
    t_execution_utc: UtcDatetime
    kickoff_utc: UtcDatetime
    book_id: NonEmptyStr
    odds_exec: DecimalOdds
    stake_eur: Annotated[float, Field(ge=0.0, allow_inf_nan=False)]

    @model_validator(mode="after")
    def _before_kickoff(self) -> ExecutionRecord:
        if self.t_execution_utc >= self.kickoff_utc:
            raise CausalityViolationError("t_execution_utc tem de ser anterior ao kickoff_utc")
        return self


class ClosingRecord(_Frozen):
    """Odds de fecho de referência (para CLV); ``closing_ts_utc <= kickoff_utc``."""

    match_id: NonEmptyStr
    market: MarketKey
    book_id: NonEmptyStr
    closing_odds: tuple[DecimalOdds, ...]
    closing_ts_utc: UtcDatetime
    kickoff_utc: UtcDatetime
    source: NonEmptyStr
    flags: Flags = ()

    @model_validator(mode="after")
    def _check(self) -> ClosingRecord:
        _check_odds_length(self.market, self.closing_odds, "ClosingRecord")
        require_closing_window(closing_ts_utc=self.closing_ts_utc, kickoff_utc=self.kickoff_utc)
        return self


def check_execution(decision: DecisionRecord, execution: ExecutionRecord) -> None:
    """Fail-closed: a execução pertence à decisão e ``t_decision <= t_execution < kickoff``."""
    if execution.decision_id != decision.decision_id:
        raise ValueError(f"execução {execution.execution_id} não pertence a {decision.decision_id}")
    if execution.kickoff_utc != decision.kickoff_utc:
        raise CausalityViolationError("kickoff_utc diferente entre decisão e execução")
    if execution.t_execution_utc < decision.t_decision_utc:
        raise CausalityViolationError("t_execution_utc anterior a t_decision_utc")


def check_closing(
    decision: DecisionRecord, execution: ExecutionRecord, closing: ClosingRecord
) -> None:
    """Fail-closed: o fecho é do mesmo jogo/mercado e ``t_execution <= closing_ts <= kickoff``."""
    check_execution(decision, execution)
    if (closing.match_id, closing.market) != (decision.match_id, decision.market):
        raise ValueError("fecho de outro jogo ou mercado")
    if closing.kickoff_utc != decision.kickoff_utc:
        raise CausalityViolationError("kickoff_utc diferente entre decisão e fecho")
    require_closing_window(
        closing_ts_utc=closing.closing_ts_utc,
        kickoff_utc=closing.kickoff_utc,
        t_execution_utc=execution.t_execution_utc,
    )


# --------------------------------------------------------------------------- mesa-feed/1


class FeedQuote(_Frozen):
    """Odds de uma casa num feed, com os seus timestamps."""

    book: NonEmptyStr
    odds: tuple[DecimalOdds, ...]
    source_ts_utc: UtcDatetime | None = None
    fetched_at_utc: UtcDatetime
    effective_ts_utc: UtcDatetime
    flags: Flags = ()

    @model_validator(mode="after")
    def _check(self) -> FeedQuote:
        _check_timestamps(
            self.source_ts_utc, self.fetched_at_utc, self.effective_ts_utc, self.flags
        )
        return self


PositiveFinite = Annotated[float, Strict(), Field(gt=0.0, allow_inf_nan=False)]
UnitInterval = Annotated[float, Strict(), Field(ge=0.0, le=1.0, allow_inf_nan=False)]


class FeedBlend(_Frozen):
    """Auditoria do blend (``mesa-feed/2``): ``p_model = pool(p_model_raw, p_market_fair, w)``.

    ``p_model_raw`` é a saída do modelo antes do blend; ``weight`` o peso do modelo no pool
    logarítmico; as componentes explicam o peso (desempenho OOS, frescura e τ até ao kickoff).
    """

    p_model_raw: tuple[OpenProbability, ...]
    weight: UnitInterval
    oos_skill: Annotated[float, Strict(), Field(ge=0.0, allow_inf_nan=False)]
    oos_matches: Annotated[int, Strict(), Field(ge=0)]
    model_freshness: Annotated[float, Strict(), Field(gt=0.0, le=1.0, allow_inf_nan=False)]
    market_freshness: Annotated[float, Strict(), Field(gt=0.0, le=1.0, allow_inf_nan=False)]
    tau_factor: Annotated[float, Strict(), Field(ge=1.0, allow_inf_nan=False)]


class FeedMatchModel(_Frozen):
    """Modelo de golos de um jogo (``mesa-feed/2``): Dixon-Coles com ``(λ, μ, ρ)`` e a grelha.

    ``fit_t_decision_utc`` é o instante de informação do ajuste (só resultados conhecidos até
    aí). O feed verifica que ``p_model_raw`` de cada mercado é reproduzível a partir destes
    parâmetros (``presentation_alerts.feed``)."""

    model_version: NonEmptyStr
    fit_t_decision_utc: UtcDatetime
    lambda_home: PositiveFinite
    lambda_away: PositiveFinite
    rho: Annotated[float, Strict(), Field(ge=-1.0, le=1.0, allow_inf_nan=False)]
    max_goals: Annotated[int, Strict(), Field(ge=1, le=30)]  # = dixon_coles.MAX_GRID_GOALS
    flags: Flags = ()


class FeedMarket(_Frozen):
    """Um mercado de um jogo no feed: referência sharp, casas alvo e probabilidades."""

    market: MarketKind
    line: StrictLine | None = None
    outcomes: tuple[str, ...]
    sharp: FeedQuote
    targets: tuple[FeedQuote, ...] = ()
    devig_method: DevigMethodName
    p_market_fair: tuple[OpenProbability, ...]
    p_model: tuple[OpenProbability, ...] | None = None
    model_version: NonEmptyStr | None = None
    p_used: tuple[OpenProbability, ...]
    p_source: ProbabilitySource
    blend: FeedBlend | None = None
    flags: Flags = ()

    @field_validator("line")
    @classmethod
    def _no_negative_zero(cls, line: float | None) -> float | None:
        return 0.0 if line == 0.0 else line  # -0.0 -> 0.0, como em MarketKey

    @model_validator(mode="after")
    def _check(self) -> FeedMarket:
        key = MarketKey(kind=self.market, line=self.line)
        if self.outcomes != key.outcomes:
            raise ValueError(f"outcomes {self.outcomes} != canónicos {key.outcomes}")
        _check_odds_length(key, self.sharp.odds, "sharp")
        for target in self.targets:
            _check_odds_length(key, target.odds, f"target {target.book}")
        books = [t.book for t in self.targets]
        if len(set(books)) != len(books):
            raise ValueError(f"casas alvo repetidas: {books}")
        _check_probability_fields(
            size=len(key.outcomes),
            p_market_fair=self.p_market_fair,
            p_model=self.p_model,
            model_version=self.model_version,
            p_used=self.p_used,
            p_source=self.p_source,
            flags=self.flags,
        )
        if QualityFlag.KELLY_BINARY_APPROX in self.flags and not is_quarter_line(self.line):
            raise ValueError("KELLY_BINARY_APPROX só se aplica a linhas x.25/x.75")
        self._check_blend(len(key.outcomes))
        return self

    def _check_blend(self, size: int) -> None:
        market_only = QualityFlag.BLEND_MARKET_ONLY in self.flags
        if self.blend is None:
            if market_only or QualityFlag.OOS_INSUFFICIENT in self.flags:
                raise ValueError("flags de blend sem bloco blend")
            return
        if self.p_model is None:
            raise ValueError("blend exige p_model (a probabilidade final do modelo)")
        _check_distribution("p_model_raw", self.blend.p_model_raw, size)
        if (self.blend.weight == 0.0) != market_only:
            raise ValueError("BLEND_MARKET_ONLY tem de acompanhar exatamente weight = 0")
        pooled = logarithmic_pool(self.blend.p_model_raw, self.p_market_fair, self.blend.weight)
        worst = max(abs(a - b) for a, b in zip(pooled, self.p_model, strict=True))
        if worst > BLEND_POOL_TOLERANCE:
            raise ValueError(
                f"p_model ≠ pool(p_model_raw, p_market_fair, weight) (diferença {worst:.3e})"
            )

    @property
    def key(self) -> MarketKey:
        return MarketKey(kind=self.market, line=self.line)

    def quotes(self) -> tuple[FeedQuote, ...]:
        return (self.sharp, *self.targets)


class FeedMatch(_Frozen):
    match_id: NonEmptyStr
    competition: NonEmptyStr
    home: NonEmptyStr
    away: NonEmptyStr
    kickoff_utc: UtcDatetime
    markets: Annotated[tuple[FeedMarket, ...], Field(min_length=1)]
    model: FeedMatchModel | None = None

    @model_validator(mode="after")
    def _check(self) -> FeedMatch:
        if self.home == self.away:
            raise ValueError(f"casa e fora iguais: {self.home!r}")
        keys = [(m.market, m.line) for m in self.markets]
        if len(set(keys)) != len(keys):
            raise ValueError(f"mercados repetidos em {self.match_id}: {keys}")
        return self


class MesaFeed(_Frozen):
    """Contrato ``mesa-feed/1`` / ``mesa-feed/2``: jogos futuros, odds e probabilidades.

    Invariantes (fail-closed): nenhum dado com ``effective_ts_utc > generated_at_utc``
    (o feed não pode conter informação que ainda não existia quando foi gerado), nenhum ajuste
    de modelo com ``fit_t_decision_utc > generated_at_utc`` e todos os jogos com
    ``kickoff_utc > generated_at_utc``. Um ficheiro ``mesa-feed/1`` não pode trazer os campos
    da v2 (``model``, ``blend``); na v2 as linhas x.25/x.75 levam ``KELLY_BINARY_APPROX``.
    """

    schema_version: Literal["mesa-feed/1", "mesa-feed/2"] = MESA_FEED_VERSION
    generated_at_utc: UtcDatetime
    model_version: NonEmptyStr
    config_hash: ConfigHash
    matches: tuple[FeedMatch, ...]

    @model_validator(mode="after")
    def _check(self) -> MesaFeed:
        ids = [m.match_id for m in self.matches]
        if len(set(ids)) != len(ids):
            raise ValueError("match_id repetido no feed")
        for match in self.matches:
            if match.kickoff_utc <= self.generated_at_utc:
                raise CausalityViolationError(
                    f"{match.match_id}: kickoff não é posterior a generated_at_utc"
                )
            self._check_version(match)
            for market in match.markets:
                for quote in market.quotes():
                    if quote.effective_ts_utc > self.generated_at_utc:
                        raise CausalityViolationError(
                            f"{match.match_id}/{quote.book}: effective_ts_utc posterior a "
                            "generated_at_utc (look-ahead no feed)"
                        )
        return self

    def _check_version(self, match: FeedMatch) -> None:
        v2 = self.schema_version == MESA_FEED_VERSION_2
        if match.model is not None:
            if not v2:
                raise ValueError(f"{match.match_id}: 'model' só existe em {MESA_FEED_VERSION_2}")
            if match.model.fit_t_decision_utc > self.generated_at_utc:
                raise CausalityViolationError(
                    f"{match.match_id}: ajuste do modelo posterior a generated_at_utc"
                )
        for market in match.markets:
            if market.blend is not None and not v2:
                raise ValueError(f"{match.match_id}: 'blend' só existe em {MESA_FEED_VERSION_2}")
            quarter = is_quarter_line(market.line)
            if v2 and quarter and QualityFlag.KELLY_BINARY_APPROX not in market.flags:
                raise ValueError(
                    f"{match.match_id}/{market.market} {market.line}: linha x.25/x.75 sem "
                    "KELLY_BINARY_APPROX"
                )
