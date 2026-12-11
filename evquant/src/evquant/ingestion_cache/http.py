"""Transporte HTTP real (casca imperativa) sobre ``urllib`` da biblioteca padrão."""

from __future__ import annotations

import urllib.error
import urllib.request

from evquant.core_contracts.errors import SourceUnavailableError
from evquant.ingestion_cache.ports import HttpRequest, HttpResponse


class UrllibTransport:
    """Envia pedidos GET; qualquer status HTTP é devolvido, falhas de rede levantam.

    As mensagens de erro usam ``request_key()`` (sem segredos), nunca o URL completo.
    """

    def __init__(self, *, user_agent: str = "evquant/0.1") -> None:
        self._user_agent = user_agent

    def send(self, request: HttpRequest, *, timeout_s: float) -> HttpResponse:
        if timeout_s <= 0:
            raise ValueError(f"timeout_s tem de ser > 0, recebido {timeout_s}")
        headers = {"User-Agent": self._user_agent, **dict(request.headers)}
        req = urllib.request.Request(request.full_url(), headers=headers, method=request.method)
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                return HttpResponse(
                    status=int(resp.status),
                    body=resp.read(),
                    headers=tuple((k.lower(), v) for k, v in resp.headers.items()),
                )
        except urllib.error.HTTPError as exc:
            body = exc.read() if exc.fp is not None else b""
            return HttpResponse(
                status=int(exc.code),
                body=body,
                headers=tuple((k.lower(), v) for k, v in (exc.headers or {}).items()),
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            raise SourceUnavailableError(
                f"{request.request_key()}: sem resposta HTTP ({type(exc).__name__})"
            ) from None
