"""Pedidos/respostas HTTP imutáveis: segredos fora de chaves, logs e repr."""

from __future__ import annotations

import pytest

from evquant.ingestion_cache.ports import HttpRequest, HttpResponse


def test_only_https() -> None:
    with pytest.raises(ValueError, match="https"):
        HttpRequest(url="http://example.com/x")


def test_duplicate_params_rejected() -> None:
    with pytest.raises(ValueError, match="repetidos"):
        HttpRequest(url="https://a.example/x", params=(("a", "1"), ("a", "2")))


def test_request_key_is_sorted_and_excludes_secrets() -> None:
    request = HttpRequest(
        url="https://a.example/x",
        params=(("z", "1"), ("apiKey", "SECRET-123"), ("a", "b c")),
        headers=(("x-api-key", "SECRET-456"),),
        secret_params=frozenset({"apiKey"}),
        secret_headers=frozenset({"X-API-KEY"}),
    )
    assert request.request_key() == "https://a.example/x?a=b+c&z=1"
    assert "SECRET-123" in request.full_url()
    for text in (repr(request), str(request), request.request_key()):
        assert "SECRET-123" not in text
        assert "SECRET-456" not in text
    assert "***" in repr(request)


def test_request_key_without_params() -> None:
    assert HttpRequest(url="https://a.example/x").request_key() == "https://a.example/x"


def test_response_header_lookup_is_case_insensitive() -> None:
    response = HttpResponse(status=200, body=b"", headers=(("x-requests-remaining", "10"),))
    assert response.header("X-Requests-Remaining") == "10"
    assert response.header("missing") is None
