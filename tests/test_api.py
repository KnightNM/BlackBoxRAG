from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

import backend_API

client = TestClient(backend_API.app)


def test_api_key_dependency_rejects_missing_key(monkeypatch):
    monkeypatch.setattr(
        backend_API,
        "settings",
        SimpleNamespace(require_api_auth=True, api_key="expected"),
    )
    with pytest.raises(HTTPException) as error:
        backend_API.require_api_key(None)
    assert error.value.status_code == 401


def test_query_returns_provenance_and_distance(monkeypatch):
    monkeypatch.setattr(backend_API, "_resolve_query_collection", lambda _topic: object())
    monkeypatch.setattr(
        backend_API.rag,
        "retrieve",
        lambda *_args: [
            (
                "Evidence text",
                0.12345,
                {"source_url": "https://example.com/source"},
            )
        ],
    )
    monkeypatch.setattr(
        backend_API.rag,
        "generate_dual_response",
        lambda *_args: ("Evidence-backed summary", '{"data": [{"metric": 42}]}'),
    )

    response = client.post("/api/query", json={"query": "What changed?", "topic": "Topic"})

    assert response.status_code == 200
    result = response.json()
    assert result["searchResults"] == [
        {
            "text": "Evidence text",
            "distance": 0.123,
            "sourceUrl": "https://example.com/source",
        }
    ]
    assert result["csvHeaders"] == ["metric"]
    assert result["csvData"] == [["42"]]


def test_query_reports_provider_failure(monkeypatch):
    monkeypatch.setattr(backend_API, "_resolve_query_collection", lambda _topic: object())

    def fail_retrieval(*_args):
        raise backend_API.rag.ProviderError("provider rejected credentials")

    monkeypatch.setattr(backend_API.rag, "retrieve", fail_retrieval)

    response = client.post("/api/query", json={"query": "What changed?", "topic": "Topic"})

    assert response.status_code == 503
    assert response.json() == {"detail": "Query provider is unavailable"}


def test_rejects_oversized_queries():
    response = client.post(
        "/api/query",
        json={"query": "x" * (backend_API.settings.max_request_chars + 1), "topic": "Topic"},
    )
    assert response.status_code == 422


def test_cors_allows_configured_origin_only():
    allowed = backend_API.settings.allowed_origins[0]
    response = client.options(
        "/api/query",
        headers={
            "Origin": allowed,
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.headers["access-control-allow-origin"] == allowed

    rejected = client.options(
        "/api/query",
        headers={
            "Origin": "https://attacker.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in rejected.headers
