"""Portas (Protocols) entre a casca imperativa e as fontes externas.

Um adaptador nunca faz I/O: constrói um :class:`HttpRequest` (puro), e interpreta os bytes de
uma :class:`HttpResponse` (puro). O envio é feito por um :class:`HttpTransport` injetado, o que
torna cada adaptador testável com respostas gravadas e permite guardar os bytes brutos antes de
os interpretar (replay determinístico).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from typing import Generic, Literal, Protocol, TypeVar
from urllib.parse import urlencode

from evquant.core_contracts.schemas import (
    MarketKind,
    SourceContextRecord,
    SourceFixtureRecord,
    SourceOddsRecord,
    SourceResultRecord,
)

T_co = TypeVar("T_co", covariant=True)

_REDACTED = "***"


@dataclass(frozen=True, slots=True)
class HttpRequest:
    """Pedido HTTP imutável. Parâmetros/cabeçalhos secretos nunca entram em chaves nem logs."""

    url: str
    params: tuple[tuple[str, str], ...] = ()
    headers: tuple[tuple[str, str], ...] = ()
    secret_params: frozenset[str] = frozenset()
    secret_headers: frozenset[str] = frozenset()
    method: Literal["GET"] = "GET"

    def __post_init__(self) -> None:
        if not self.url.startswith("https://"):
            raise ValueError(f"só são permitidos pedidos https: {self.url!r}")
        names = [k for k, _ in self.params]
        if len(set(names)) != len(names):
            raise ValueError(f"parâmetros repetidos: {names}")

    def request_key(self) -> str:
        """Identidade determinística do pedido (URL + parâmetros não secretos ordenados)."""
        public = sorted((k, v) for k, v in self.params if k not in self.secret_params)
        return self.url + ("?" + urlencode(public) if public else "")

    def full_url(self) -> str:
        """URL completo para envio (inclui segredos: nunca registar este valor)."""
        return self.url + ("?" + urlencode(self.params) if self.params else "")

    def __repr__(self) -> str:
        params = [(k, _REDACTED if k in self.secret_params else v) for k, v in self.params]
        headers = [
            (k, _REDACTED if k.lower() in {s.lower() for s in self.secret_headers} else v)
            for k, v in self.headers
        ]
        return f"HttpRequest({self.method} {self.url}, params={params}, headers={headers})"

    __str__ = __repr__


@dataclass(frozen=True, slots=True)
class HttpResponse:
    """Resposta HTTP. Nomes de cabeçalho em minúsculas."""

    status: int
    body: bytes
    headers: tuple[tuple[str, str], ...] = ()

    def header(self, name: str) -> str | None:
        wanted = name.lower()
        for key, value in self.headers:
            if key == wanted:
                return value
        return None


class HttpTransport(Protocol):
    """Envio de pedidos. Levanta ``SourceUnavailableError`` se não houver resposta HTTP."""

    def send(self, request: HttpRequest, *, timeout_s: float) -> HttpResponse:
        """Envia ``request`` e devolve a resposta, qualquer que seja o status HTTP."""


class ResponseKind(StrEnum):
    OK = "ok"
    RATE_LIMITED = "rate_limited"
    QUOTA_EXHAUSTED = "quota_exhausted"
    CLIENT_ERROR = "client_error"
    SERVER_ERROR = "server_error"


@dataclass(frozen=True, slots=True)
class ResponseClass:
    kind: ResponseKind
    retry_after_s: float | None = None
    detail: str = ""


@dataclass(frozen=True, slots=True)
class QuotaObservation:
    """Estado de quota reportado pela fonte (qualquer campo pode faltar)."""

    remaining: int | None = None
    used: int | None = None
    limit: int | None = None
    last_cost: int | None = None


@dataclass(frozen=True, slots=True)
class RejectedRow:
    """Registo recusado na fronteira (fail-closed por registo) e o motivo."""

    locator: str
    reason: str


@dataclass(frozen=True, slots=True)
class ParseReport(Generic[T_co]):
    records: tuple[T_co, ...]
    rejected: tuple[RejectedRow, ...] = ()
    skipped: int = 0


@dataclass(frozen=True, slots=True)
class OddsQuery:
    """Pedido de odds independente da fonte; cada adaptador interpreta os aliases nativos."""

    competition_aliases: tuple[str, ...]
    markets: tuple[MarketKind, ...] = (MarketKind.ONE_X_TWO,)
    book_aliases: tuple[str, ...] = ()
    regions: tuple[str, ...] = ()
    commence_from_utc: datetime | None = None
    commence_to_utc: datetime | None = None


@dataclass(frozen=True, slots=True)
class HistoryBatch:
    """Conteúdo de um ficheiro histórico: jogos, odds pré-fecho, odds de fecho e resultados."""

    fixtures: tuple[SourceFixtureRecord, ...]
    odds: tuple[SourceOddsRecord, ...]
    closing: tuple[SourceOddsRecord, ...]
    results: tuple[SourceResultRecord, ...]
    rejected: tuple[RejectedRow, ...] = field(default=())


class SourceClient(Protocol):
    """O que o ``Fetcher`` precisa de saber sobre uma fonte para a chamar com segurança."""

    @property
    def source_id(self) -> str:
        """Identificador estável da fonte (chave de quotas, breaker e snapshots)."""

    def request_cost(self, request: HttpRequest) -> int:
        """Custo do pedido na quota da fonte (documentado por cada adaptador)."""

    def classify(self, response: HttpResponse) -> ResponseClass:
        """Classifica a resposta (ok, rate limit, quota esgotada, erro do cliente/servidor)."""

    def quota_observation(self, response: HttpResponse) -> QuotaObservation | None:
        """Quota reportada na resposta, se a fonte a publicar."""


class OddsSource(SourceClient, Protocol):
    def build_odds_request(self, query: OddsQuery) -> HttpRequest:
        """Pedido de odds para ``query`` (puro)."""

    def parse_odds(self, body: bytes, *, fetched_at_utc: datetime) -> ParseReport[SourceOddsRecord]:
        """Interpreta a resposta de odds; registos inválidos vão para ``rejected``."""


class FixtureSource(SourceClient, Protocol):
    def parse_fixtures(
        self, body: bytes, *, fetched_at_utc: datetime
    ) -> ParseReport[SourceFixtureRecord]:
        """Extrai os jogos (com kickoff UTC) de uma resposta desta fonte."""


class HistorySource(SourceClient, Protocol):
    def build_history_request(self, competition_alias: str, season_start_year: int) -> HttpRequest:
        """Pedido do ficheiro histórico de uma competição e época."""

    def parse_history(self, body: bytes, *, fetched_at_utc: datetime) -> HistoryBatch:
        """Interpreta o ficheiro histórico completo."""


class ContextSource(SourceClient, Protocol):
    def build_context_request(self, source_event_ids: Sequence[str]) -> HttpRequest:
        """Pedido de contexto (onzes, lesões, castigos) para os eventos indicados."""

    def parse_context(
        self, body: bytes, *, fetched_at_utc: datetime
    ) -> ParseReport[SourceContextRecord]:
        """Interpreta a resposta de contexto."""
