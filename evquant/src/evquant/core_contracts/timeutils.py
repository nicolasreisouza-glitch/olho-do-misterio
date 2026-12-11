"""Tempo UTC estrito e invariantes causais (funções puras; o relógio entra por ``Clock``).

Convenções:

* Todo o ``datetime`` do sistema é timezone-aware e normalizado para UTC. Um ``datetime`` naive
  levanta :class:`NaiveDatetimeError` (fail-closed) — nunca se assume um fuso por omissão.
* ``effective_ts_utc`` é o instante mínimo a partir do qual um dado existia *no sistema*:
  ``max(source_ts_utc, fetched_at_utc)``. Se a fonte declarar um instante posterior à recolha,
  o relógio dela está adiantado: usa-se esse instante (mais tardio, logo conservador contra
  look-ahead) e marca-se ``CLOCK_SKEW``.
* Dados históricos sem hora real de recolha usam um proxy documentado e são marcados com
  ``BACKFILL_PROXY_TS`` (ver :func:`backfill_effective_ts`).
* Invariante de decisão: ``effective_ts_utc <= t_decision_utc < kickoff_utc``.
* Invariante de fecho: ``closing_ts_utc <= kickoff_utc`` e, pós-execução,
  ``closing_ts_utc >= t_execution_utc``.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Annotated, Final, Protocol

from pydantic import AfterValidator, BeforeValidator

from evquant.core_contracts.errors import CausalityViolationError, NaiveDatetimeError
from evquant.core_contracts.quality import QualityFlag

# Formato de persistência: largura fixa, logo a ordem lexicográfica é a cronológica.
_DB_FORMAT: Final = "%Y-%m-%dT%H:%M:%S.%fZ"
_DB_LENGTH: Final = len("2026-01-01T00:00:00.000000Z")


def ensure_utc(value: datetime, *, field: str = "datetime") -> datetime:
    """Devolve ``value`` convertido para UTC; levanta se for naive ou não for ``datetime``."""
    if not isinstance(value, datetime):
        raise NaiveDatetimeError(f"{field}: esperado datetime, recebido {type(value).__name__}")
    if value.tzinfo is None or value.utcoffset() is None:
        raise NaiveDatetimeError(f"{field}: datetime naive (sem tzinfo) é proibido: {value!r}")
    return value.astimezone(UTC)


def _validate_utc(value: datetime) -> datetime:
    return ensure_utc(value, field="UtcDatetime")


# Texto aceite: data e hora ISO 8601 (separador T/t/espaço, segundos e fração opcionais, fuso
# Z/z ou ±HH:MM/±HHMM). O fuso não é exigido aqui para que um texto naive chegue a
# ``ensure_utc`` e falhe com ``NaiveDatetimeError``. Espelhado em ``app/quant.js``.
ISO_DATETIME_PATTERN: Final = re.compile(
    r"\d{4}-\d{2}-\d{2}[Tt ]\d{2}:\d{2}(?::\d{2}(?:[.,]\d+)?)?(?:[Zz]|[+-]\d{2}:?\d{2})?"
)


def _require_iso_text(value: object) -> object:
    """Recusa números (Unix time), datas sem hora e textos fora de ISO 8601.

    O pydantic aceitaria ``1767814200`` ou ``"1767814200"`` como instante: num contrato de
    dados isso esconde erros de coluna, por isso só ``datetime`` ou texto ISO passam.
    """
    if isinstance(value, datetime):
        return value
    if isinstance(value, str) and ISO_DATETIME_PATTERN.fullmatch(value):
        return value
    raise ValueError(
        f"UtcDatetime: esperado datetime ou texto ISO 8601 com fuso, recebido {value!r}"
    )


UtcDatetime = Annotated[datetime, BeforeValidator(_require_iso_text), AfterValidator(_validate_utc)]
"""Tipo pydantic: aceita apenas datetimes (ou texto ISO 8601) com fuso e normaliza-os para UTC."""


class Clock(Protocol):
    """Fonte de tempo injetada. Só a casca imperativa tem implementações reais."""

    def now_utc(self) -> datetime:
        """Instante atual, timezone-aware, em UTC."""


@dataclass(frozen=True, slots=True)
class EffectiveTimestamp:
    """Resultado de :func:`effective_ts`: instante efetivo e flags de qualidade associadas."""

    effective_ts_utc: datetime
    flags: frozenset[QualityFlag]


def effective_ts(
    fetched_at_utc: datetime, source_ts_utc: datetime | None = None
) -> EffectiveTimestamp:
    """``max(source_ts_utc, fetched_at_utc)``, com ``CLOCK_SKEW`` se a fonte estiver adiantada."""
    fetched = ensure_utc(fetched_at_utc, field="fetched_at_utc")
    if source_ts_utc is None:
        return EffectiveTimestamp(fetched, frozenset())
    source = ensure_utc(source_ts_utc, field="source_ts_utc")
    if source > fetched:
        return EffectiveTimestamp(source, frozenset({QualityFlag.CLOCK_SKEW}))
    return EffectiveTimestamp(fetched, frozenset())


def backfill_effective_ts(proxy_ts_utc: datetime) -> EffectiveTimestamp:
    """Instante efetivo de um dado histórico sem hora de recolha: o proxy documentado.

    O proxy tem de ser conservador (igual ou posterior à disponibilidade real) para que um
    backtest nunca use um dado antes de ele existir; cada adaptador documenta o seu.
    """
    return EffectiveTimestamp(
        ensure_utc(proxy_ts_utc, field="proxy_ts_utc"),
        frozenset({QualityFlag.BACKFILL_PROXY_TS}),
    )


def timestamps_consistent(
    *,
    source_ts_utc: datetime | None,
    fetched_at_utc: datetime,
    effective_ts_utc: datetime,
    flags: frozenset[QualityFlag] | tuple[QualityFlag, ...],
) -> str | None:
    """Verifica a regra de ``effective_ts``; devolve a descrição do erro ou ``None`` se válido.

    Com ``BACKFILL_PROXY_TS`` o efetivo é um proxy e não se relaciona com ``fetched_at``.
    """
    if QualityFlag.BACKFILL_PROXY_TS in flags:
        return None
    expected = effective_ts(fetched_at_utc, source_ts_utc)
    if ensure_utc(effective_ts_utc, field="effective_ts_utc") != expected.effective_ts_utc:
        return (
            f"effective_ts_utc={effective_ts_utc.isoformat()} difere de "
            f"max(source_ts, fetched_at)={expected.effective_ts_utc.isoformat()}"
        )
    has_skew = QualityFlag.CLOCK_SKEW in flags
    if has_skew != (QualityFlag.CLOCK_SKEW in expected.flags):
        return "flag CLOCK_SKEW incoerente com source_ts_utc > fetched_at_utc"
    return None


def require_decision_window(
    *, effective_ts_utc: datetime, t_decision_utc: datetime, kickoff_utc: datetime
) -> None:
    """Fail-closed: exige ``effective_ts_utc <= t_decision_utc < kickoff_utc``."""
    eff = ensure_utc(effective_ts_utc, field="effective_ts_utc")
    dec = ensure_utc(t_decision_utc, field="t_decision_utc")
    kick = ensure_utc(kickoff_utc, field="kickoff_utc")
    if eff > dec:
        raise CausalityViolationError(
            f"look-ahead: effective_ts_utc {eff.isoformat()} > t_decision_utc {dec.isoformat()}"
        )
    if dec >= kick:
        raise CausalityViolationError(
            f"t_decision_utc {dec.isoformat()} não é anterior ao kickoff {kick.isoformat()}"
        )


def require_closing_window(
    *,
    closing_ts_utc: datetime,
    kickoff_utc: datetime,
    t_execution_utc: datetime | None = None,
) -> None:
    """Fail-closed: exige ``closing_ts <= kickoff`` e, se dado, ``closing_ts >= t_execution``."""
    close = ensure_utc(closing_ts_utc, field="closing_ts_utc")
    kick = ensure_utc(kickoff_utc, field="kickoff_utc")
    if close > kick:
        raise CausalityViolationError(
            f"closing_ts_utc {close.isoformat()} > kickoff_utc {kick.isoformat()}"
        )
    if t_execution_utc is not None:
        execu = ensure_utc(t_execution_utc, field="t_execution_utc")
        if close < execu:
            raise CausalityViolationError(
                f"closing_ts_utc {close.isoformat()} < t_execution_utc {execu.isoformat()}"
            )


def to_db_text(value: datetime) -> str:
    """Serialização de largura fixa em UTC (``YYYY-MM-DDTHH:MM:SS.ffffffZ``)."""
    out = ensure_utc(value).strftime(_DB_FORMAT)
    if len(out) != _DB_LENGTH:
        raise NaiveDatetimeError(f"ano fora de 1000–9999 não é serializável: {value!r}")
    return out


_DB_PATTERN: Final = re.compile(r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z")


def from_db_text(text: str) -> datetime:
    """Inverso exato de :func:`to_db_text`; rejeita qualquer outro formato.

    O ``strptime`` sozinho aceitaria, p. ex., dia com espaço (``"- 7T"``) com a mesma largura.
    """
    if len(text) != _DB_LENGTH or not _DB_PATTERN.fullmatch(text):
        raise ValueError(f"timestamp persistido com formato inválido: {text!r}")
    return datetime.strptime(text, _DB_FORMAT).replace(tzinfo=UTC)


def epoch_microseconds(value: datetime) -> int:
    """Microssegundos desde 1970-01-01T00:00:00Z, exatos (sem vírgula flutuante)."""
    delta = ensure_utc(value) - datetime(1970, 1, 1, tzinfo=UTC)
    return delta // timedelta(microseconds=1)
