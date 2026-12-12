"""Contrato ``mesa-status/1``: o estado do orquestrador que a Mesa mostra no painel «Config rápida».

O orquestrador grava-o (``data/mesa-status.json``, ao lado do feed) em cada ciclo e em
``status``; a API serve-o em ``GET /v1/status``. **Nunca** contém chaves: só se cada uma está
configurada. As quotas vêm do registo local (rebaseado aos cabeçalhos ``x-requests-*`` da The Odds
API pela sonda gratuita), com o período da fonte (a The Odds API conta créditos por **mês**).
"""

from __future__ import annotations

from typing import Annotated, Final, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from evquant.core_contracts.errors import FeedFormatError
from evquant.core_contracts.schemas import NonEmptyStr
from evquant.core_contracts.timeutils import UtcDatetime

MESA_STATUS_VERSION: Final = "mesa-status/1"
Count = Annotated[int, Field(ge=0, strict=True)]


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class KeyStatus(_Frozen):
    """Variável de ambiente de uma chave e se está preenchida (o valor nunca sai do processo)."""

    name: NonEmptyStr
    configured: StrictBool
    required: StrictBool


class QuotaStatus(_Frozen):
    source: NonEmptyStr
    used: Count
    limit: Annotated[int, Field(gt=0, strict=True)]
    remaining: Count
    period: Literal["day", "month"]
    circuit: NonEmptyStr | None = None

    @model_validator(mode="after")
    def _check(self) -> QuotaStatus:
        if self.remaining > self.limit:
            raise ValueError("remaining > limit")
        return self


class MesaStatus(_Frozen):
    schema_version: Literal["mesa-status/1"] = MESA_STATUS_VERSION
    generated_at_utc: UtcDatetime
    keys: tuple[KeyStatus, ...]
    quotas: tuple[QuotaStatus, ...]
    last_cycle_utc: UtcDatetime | None = None
    cycle_counts: dict[NonEmptyStr, Count] = Field(default_factory=dict)
    next_odds_requests: Count = 0
    next_odds_credits: Count = 0
    feed_generated_at_utc: UtcDatetime | None = None
    feed_matches: Count | None = None
    feed_synthetic: StrictBool | None = None
    provisional_teams: tuple[NonEmptyStr, ...] = ()
    notes: tuple[str, ...] = ()

    @model_validator(mode="after")
    def _check(self) -> MesaStatus:
        if self.last_cycle_utc is not None and self.last_cycle_utc > self.generated_at_utc:
            raise ValueError("último ciclo posterior a generated_at_utc")
        if (self.feed_generated_at_utc is None) != (self.feed_matches is None):
            raise ValueError("feed_generated_at_utc e feed_matches vão juntos")
        return self


def status_to_json(status: MesaStatus) -> str:
    return status.model_dump_json(indent=1)


def read_status_json(text: str | bytes) -> MesaStatus:
    """Lê e valida (``FeedFormatError`` se inválido)."""
    try:
        return MesaStatus.model_validate_json(text)
    except ValueError as exc:
        raise FeedFormatError(f"mesa-status inválido: {exc}") from None
