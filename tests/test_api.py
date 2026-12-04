from types import SimpleNamespace
from unittest.mock import patch

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors as genai_errors

from src.api import app
from src.schemas import GenerationResponse, HealthResponse, IngestResponse


@pytest.fixture
def configured_env(monkeypatch: pytest.MonkeyPatch) -> str:
    api_key = "test-devdocs-api-key"
    monkeypatch.setenv("DEV_DOCS_API_KEY", api_key)
    monkeypatch.setenv("MOCK_LLM", "1")
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    return api_key


def test_health_endpoint_is_unauthenticated_and_reports_indexed_chunks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GET /health works without X-API-Key and reports chunks loaded from docs/*.md."""
    monkeypatch.delenv("DEV_DOCS_API_KEY", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)

    with TestClient(app) as client:
        response = client.get("/health")

    assert response.status_code == 200
    parsed = HealthResponse.model_validate(response.json())
    assert parsed.status == "ok"
    assert parsed.indexed_chunks > 0


def test_openapi_exposes_x_api_key_security_scheme() -> None:
    """Swagger /docs Authorize button requires an apiKey security scheme for X-API-Key."""
    with TestClient(app) as client:
        schema = client.get("/openapi.json").json()

    schemes = schema["components"]["securitySchemes"]
    assert "APIKeyHeader" in schemes
    assert schemes["APIKeyHeader"]["type"] == "apiKey"
    assert schemes["APIKeyHeader"]["in"] == "header"
    assert schemes["APIKeyHeader"]["name"] == "X-API-Key"


def test_protected_endpoints_fail_closed_without_valid_api_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """POST /query and POST /ingest return 401 when env key is unset, missing, or invalid."""
    monkeypatch.delenv("DEV_DOCS_API_KEY", raising=False)
    monkeypatch.delenv("API_KEY", raising=False)

    with TestClient(app) as client:
        # Fail-closed when server key env var is unset
        res_unset = client.post(
            "/query",
            json={"query": "How does authentication work?"},
            headers={"X-API-Key": "any-key"},
        )
        assert res_unset.status_code == 401

        monkeypatch.setenv("DEV_DOCS_API_KEY", "expected-secret")

        # Missing header
        res_missing = client.post(
            "/query",
            json={"query": "How does authentication work?"},
        )
        assert res_missing.status_code == 401

        # Wrong header on /query
        res_wrong_query = client.post(
            "/query",
            json={"query": "How does authentication work?"},
            headers={"X-API-Key": "wrong-secret"},
        )
        assert res_wrong_query.status_code == 401

        # Wrong header on /ingest
        res_wrong_ingest = client.post(
            "/ingest",
            json={"content": "## Test\nBody", "source": "docs/test.md"},
            headers={"X-API-Key": "wrong-secret"},
        )
        assert res_wrong_ingest.status_code == 401


def test_query_endpoint_retrieves_real_docs_and_returns_citations(
    configured_env: str,
) -> None:
    """POST /query retrieves real docs/*.md chunks via NumpyRetriever and returns citations."""
    with TestClient(app) as client:
        response = client.post(
            "/query",
            json={"query": "How does X-API-Key authentication work with secrets.compare_digest?"},
            headers={"X-API-Key": configured_env},
        )

    assert response.status_code == 200
    parsed = GenerationResponse.model_validate(response.json())
    assert len(parsed.answer) > 0
    assert any(citation.startswith("docs/") for citation in parsed.citations)


def test_ingest_then_query_retrieves_newly_indexed_document(
    configured_env: str,
) -> None:
    """POST /ingest dynamically indexes markdown so POST /query can retrieve it immediately."""
    unique_doc = (
        "# Quantum Flux Guide\n\n"
        "## Flux Capacitor Calibration\n"
        "Calibrate the dilithium flux capacitor at 1.21 gigawatts before warp ignition.\n"
    )

    with TestClient(app) as client:
        ingest_res = client.post(
            "/ingest",
            json={"content": unique_doc, "source": "docs/quantum_flux.md"},
            headers={"X-API-Key": configured_env},
        )
        assert ingest_res.status_code == 200
        ingested = IngestResponse.model_validate(ingest_res.json())
        assert ingested.source == "docs/quantum_flux.md"
        assert ingested.chunks_added == 1

        query_res = client.post(
            "/query",
            json={"query": "How do I calibrate the dilithium flux capacitor at 1.21 gigawatts?"},
            headers={"X-API-Key": configured_env},
        )

    assert query_res.status_code == 200
    parsed = GenerationResponse.model_validate(query_res.json())
    assert "docs/quantum_flux.md#Flux Capacitor Calibration" in parsed.citations


def test_query_request_validation_enforces_bounds(configured_env: str) -> None:
    """QueryRequest enforces max_length on query and le=20 on top_k."""
    with TestClient(app) as client:
        too_long = client.post(
            "/query",
            json={"query": "a" * 2001, "top_k": 5},
            headers={"X-API-Key": configured_env},
        )
        assert too_long.status_code == 422

        bad_top_k = client.post(
            "/query",
            json={"query": "How does auth work?", "top_k": 21},
            headers={"X-API-Key": configured_env},
        )
        assert bad_top_k.status_code == 422


@pytest.mark.parametrize(
    ("exc", "expected_status", "expected_snippet"),
    [
        (
            genai_errors.ClientError(401, {"error": {"message": "API key invalid: AIzaSecret"}}),
            502,
            "authentication failed",
        ),
        (
            genai_errors.ClientError(429, {"error": {"message": "Quota exceeded"}}),
            429,
            "rate limit",
        ),
        (
            httpx.ConnectError("Connection refused to internal host"),
            503,
            "network error",
        ),
    ],
)
def test_query_endpoint_sanitizes_gemini_sdk_errors(
    monkeypatch: pytest.MonkeyPatch,
    exc: Exception,
    expected_status: int,
    expected_snippet: str,
) -> None:
    """Upstream Gemini 401/429/network errors return sanitized HTTP 502/429/503 JSON."""
    monkeypatch.setenv("DEV_DOCS_API_KEY", "test-key")
    monkeypatch.setenv("MOCK_LLM", "0")

    failing_client = SimpleNamespace(
        models=SimpleNamespace(generate_content=lambda model, contents: (_ for _ in ()).throw(exc))
    )

    with (
        patch("src.generator.genai.Client", return_value=failing_client),
        TestClient(app) as client,
    ):
        response = client.post(
            "/query",
            json={"query": "How does X-API-Key authentication work with secrets.compare_digest?"},
            headers={"X-API-Key": "test-key"},
        )

    assert response.status_code == expected_status
    detail = response.json()["detail"]
    assert expected_snippet in detail.lower()
    assert "AIzaSecret" not in detail
    assert "internal host" not in detail
