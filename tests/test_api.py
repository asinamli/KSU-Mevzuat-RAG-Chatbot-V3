import logging

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

import api

client = TestClient(api.app)


@pytest.fixture(autouse=True)
def clear_sessions():
    api.sessions.clear()
    yield
    api.sessions.clear()


def test_root_endpoint():
    response = client.get("/")

    assert response.status_code == 200

    body = response.json()
    assert body["message"] == "KSÜ Mevzuat RAG API Çalışıyor!"
    assert body["version"] == "2.2.0"


def test_health_endpoint():
    response = client.get("/health")

    assert response.status_code == 200

    body = response.json()
    assert body["status"] in {"healthy", "degraded"}
    assert isinstance(body["rag_ready"], bool)
    assert body["model"] == api.rag_llm.MODEL_NAME
    assert body["collection"] == api.rag_llm.COLLECTION_NAME


def test_health_is_healthy_even_when_rag_is_not_ready(monkeypatch):
    monkeypatch.setattr(api.rag_llm, "embed_model", None)
    monkeypatch.setattr(api.rag_llm, "client", None)

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_ask_endpoint_returns_rag_answer(monkeypatch):
    retrieved = [
        {
            "source": "test-belge.pdf",
            "source_url": "https://example.com/test-belge.pdf",
            "text": "Test içerik",
        }
    ]

    def fake_ask(**kwargs):
        return (
            "Test cevabı",
            ["test-belge.pdf"],
            0.126,
            retrieved,
        )

    monkeypatch.setattr(api.rag_llm, "ask", fake_ask)

    response = client.post(
        "/ask",
        json={"question": "Test sorusu"},
    )

    assert response.status_code == 200

    body = response.json()

    assert set(body) == {
        "answer",
        "sources",
        "source_links",
        "duration",
        "retrieved",
        "session_id",
        "needs_clarification",
        "clarification_options",
    }
    assert body["answer"] == "Test cevabı"
    assert body["sources"] == ["test-belge.pdf"]
    assert body["source_links"] == [
        {
            "source": "test-belge.pdf",
            "url": "https://example.com/test-belge.pdf",
        }
    ]
    assert body["duration"] == 0.13
    assert body["retrieved"] == retrieved
    assert body["session_id"]
    assert body["needs_clarification"] is False
    assert body["clarification_options"] is None


def test_ask_does_not_expose_internal_exception_details(monkeypatch):
    sensitive_detail = r"C:\secret\internal\data.db"

    def fail_ask(*args, **kwargs):
        raise RuntimeError(sensitive_detail)

    monkeypatch.setattr(api.rag_llm, "ask", fail_ask)

    response = client.post(
        "/ask",
        json={"question": "Test sorusu"},
    )

    assert response.status_code == 500
    assert sensitive_detail not in response.json()["detail"]


def test_ask_handles_ollama_response_error_without_leaking_details(monkeypatch):
    rag = api.rag_llm
    sensitive_detail = "Synthetic llama-server CUDA failure: 0xc0000409"
    session_id = "ollama-response-error"
    hit = rag.RankedHit(
        payload={
            "source": "test-belge.pdf",
            "text": "Mezuniyet başvurusu öğrenci işleri birimine yapılır.",
        },
        score=0.95,
        dense_score=0.95,
        lexical_score=0.0,
        rerank_score=0.95,
    )
    chat_calls = []

    def fail_chat(**kwargs):
        chat_calls.append(kwargs)
        raise rag.ollama.ResponseError(sensitive_detail, status_code=500)

    monkeypatch.setattr(rag, "embed_model", object())
    monkeypatch.setattr(rag, "client", object())
    monkeypatch.setattr(rag, "_retrieve", lambda *args, **kwargs: [hit])
    monkeypatch.setattr(rag.ollama, "chat", fail_chat)

    response = client.post(
        "/ask",
        json={"question": "Mezuniyet başvurusu nereye yapılır?", "session_id": session_id},
    )
    history = client.get(f"/session/{session_id}/history").json()["history"]

    assert len(chat_calls) == 1
    assert response.status_code == 500
    assert response.json() == {"detail": "Sistem hatası"}
    assert sensitive_detail not in response.text
    assert history == []


def test_ask_rejects_empty_question():
    response = client.post(
        "/ask",
        json={"question": ""},
    )

    assert response.status_code == 422


def test_clarify_requires_clarification_parameter():
    response = client.post(
        "/ask/clarify",
        json={"question": "Test sorusu"},
    )

    assert response.status_code == 400


def test_session_history_and_delete(monkeypatch):
    def fake_ask(**kwargs):
        return (
            "Test cevabı",
            [],
            0.10,
            [],
        )

    monkeypatch.setattr(api.rag_llm, "ask", fake_ask)

    ask_response = client.post(
        "/ask",
        json={
            "question": "Test sorusu",
            "session_id": "test-session",
        },
    )

    assert ask_response.status_code == 200

    history_response = client.get(
        "/session/test-session/history"
    )

    assert history_response.status_code == 200
    assert history_response.json()["history"] == [
        {"role": "user", "content": "Test sorusu"},
        {"role": "assistant", "content": "Test cevabı"},
    ]

    delete_response = client.delete(
        "/session/test-session"
    )

    assert delete_response.status_code == 200

    history_after_delete = client.get(
        "/session/test-session/history"
    )

    assert history_after_delete.json()["history"] == []


def test_ask_endpoint_returns_clarification(monkeypatch):
    def fake_ask(**kwargs):
        return (
            f"{api.rag_llm.CLARIFY_PREFIX}|term_scope|normal_donem,yaz_okulu|Hangi dönem için soruyorsunuz?",
            [],
            0.10,
            [],
        )

    monkeypatch.setattr(api.rag_llm, "ask", fake_ask)

    response = client.post(
        "/ask",
        json={
            "question": "Kaç AKTS alabilirim?",
            "session_id": "clarification-session",
        },
    )

    assert response.status_code == 200

    body = response.json()

    assert body["answer"] == "Hangi dönem için soruyorsunuz?"
    assert body["sources"] == []
    assert body["source_links"] == []
    assert body["duration"] == 0.10
    assert body["retrieved"] == []
    assert body["session_id"] == "clarification-session"
    assert body["needs_clarification"] is True
    assert body["clarification_options"] == {
        "type": "term_scope",
        "message": "Hangi dönem için soruyorsunuz?",
        "options": [
            {
                "value": "normal_donem",
                "label": "Normal dönem",
            },
            {
                "value": "yaz_okulu",
                "label": "Yaz öğretimi",
            },
        ],
    }


def test_ask_applies_clarification_to_original_question(monkeypatch):
    calls = []

    def fake_ask(**kwargs):
        calls.append(kwargs)

        if len(calls) == 1:
            return (
                f"{api.rag_llm.CLARIFY_PREFIX}|term_scope|normal_donem,yaz_okulu|Hangi dönem için soruyorsunuz?",
                [],
                0.10,
                [],
            )

        return (
            "Yaz öğretimi için test cevabı",
            [],
            0.20,
            [],
        )

    monkeypatch.setattr(api.rag_llm, "ask", fake_ask)

    first_response = client.post(
        "/ask",
        json={
            "question": "Kaç AKTS alabilirim?",
            "session_id": "clarification-session",
        },
    )

    assert first_response.status_code == 200
    assert first_response.json()["needs_clarification"] is True

    second_response = client.post(
        "/ask",
        json={
            "question": "yaz_okulu",
            "session_id": "clarification-session",
            "clarification": {
                "term_scope": "yaz_okulu",
            },
        },
    )

    assert second_response.status_code == 200

    body = second_response.json()

    assert body["answer"] == "Yaz öğretimi için test cevabı"
    assert body["session_id"] == "clarification-session"
    assert body["needs_clarification"] is False
    assert body["clarification_options"] is None

    assert calls[1]["question"] == "Kaç AKTS alabilirim?"
    assert calls[1]["filter_params"] == {
        "term_scope": "yaz_okulu",
    }


def test_create_app_rejects_invalid_settings(monkeypatch):
    monkeypatch.setenv("QDRANT_URL", "")

    with pytest.raises(ValidationError, match="QDRANT_URL"):
        api.create_app()


def test_startup_marks_rag_not_ready_when_initialization_fails(monkeypatch):
    def fail_initialize():
        raise RuntimeError("test initialization failure")

    monkeypatch.setattr(api.rag_llm, "initialize_rag", fail_initialize)

    with TestClient(api.app) as test_client:
        assert test_client.app.state.rag_ready is False


def test_startup_marks_rag_ready_when_initialization_succeeds(monkeypatch):
    monkeypatch.setattr(api.rag_llm, "initialize_rag", lambda: None)

    with TestClient(api.app) as test_client:
        assert test_client.app.state.rag_ready is True


def test_ready_returns_503_when_rag_is_not_ready(monkeypatch):
    def fail_initialize():
        raise RuntimeError("test initialization failure")

    monkeypatch.setattr(api.rag_llm, "initialize_rag", fail_initialize)

    with TestClient(api.app) as test_client:
        response = test_client.get("/ready")

    assert response.status_code == 503


def test_ready_returns_200_when_rag_is_ready(monkeypatch):
    monkeypatch.setattr(api.rag_llm, "initialize_rag", lambda: None)

    with TestClient(api.app) as test_client:
        response = test_client.get("/ready")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ready",
        "rag_ready": True,
    }


def test_unhandled_exception_returns_safe_error_contract(monkeypatch):
    sensitive_detail = r"C:\secret\internal\data.db"

    class FailingSessions(dict):
        def __contains__(self, key):
            raise RuntimeError(sensitive_detail)

    monkeypatch.setattr(api, "sessions", FailingSessions())

    test_client = TestClient(
        api.app,
        raise_server_exceptions=False,
    )

    response = test_client.delete("/session/test-session")

    assert response.status_code == 500
    assert response.json() == {
        "detail": "Sistem hatası",
    }
    assert sensitive_detail not in response.text


def test_response_includes_request_id_header():
    response = client.get("/health")

    assert response.status_code == 200
    assert response.headers.get("X-Request-ID")


def test_response_preserves_incoming_request_id():
    request_id = "test-request-id-123"

    response = client.get(
        "/health",
        headers={"X-Request-ID": request_id},
    )

    assert response.status_code == 200
    assert response.headers["X-Request-ID"] == request_id


def test_request_completion_log_includes_request_context(caplog):
    request_id = "test-request-id-123"

    with caplog.at_level(logging.INFO, logger=api.logger.name):
        response = client.get(
            "/health",
            headers={"X-Request-ID": request_id},
        )

    assert response.status_code == 200

    record = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "request_completed"
    )

    assert record.request_id == request_id
    assert record.method == "GET"
    assert record.path == "/health"
    assert record.status_code == 200
    assert isinstance(record.duration_ms, (int, float))
    assert record.duration_ms >= 0

    message = record.getMessage()
    assert "event=request_completed" in message
    assert f"request_id={request_id}" in message
    assert "method=GET" in message
    assert "path=/health" in message
    assert "status_code=200" in message


def test_failed_request_log_includes_request_context(monkeypatch, caplog):
    request_id = "failed-request-id-123"

    class FailingSessions(dict):
        def __contains__(self, key):
            raise RuntimeError("test failure")

    monkeypatch.setattr(api, "sessions", FailingSessions())

    test_client = TestClient(
        api.app,
        raise_server_exceptions=False,
    )

    with caplog.at_level(logging.INFO, logger=api.logger.name):
        response = test_client.delete(
            "/session/test-session",
            headers={"X-Request-ID": request_id},
        )

    assert response.status_code == 500

    record = next(
        record
        for record in caplog.records
        if getattr(record, "event", None) == "request_failed"
    )

    assert record.request_id == request_id
    assert record.method == "DELETE"
    assert record.path == "/session/test-session"
    assert record.status_code == 500
    assert isinstance(record.duration_ms, (int, float))
    assert record.duration_ms >= 0

    message = record.getMessage()
    assert "event=request_failed" in message
    assert f"request_id={request_id}" in message
    assert "method=DELETE" in message
    assert "path=/session/test-session" in message
    assert "status_code=500" in message


@pytest.fixture
def cors_allowed_origins():
    return '["http://localhost:5500"]'


@pytest.fixture
def cors_client(monkeypatch, cors_allowed_origins):
    monkeypatch.setenv("CORS_ALLOWED_ORIGINS", cors_allowed_origins)
    monkeypatch.setattr(api.rag_llm, "initialize_rag", lambda: None)

    with TestClient(api.create_app()) as test_client:
        yield test_client


def test_cors_preflight_allows_configured_origin(cors_client):
    origin = "http://localhost:5500"
    response = cors_client.options(
        "/ask",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )

    assert response.status_code == 200
    assert response.headers.get("Access-Control-Allow-Origin") == origin


def test_cors_preflight_omits_header_for_untrusted_origin(cors_client):
    response = cors_client.options(
        "/ask",
        headers={
            "Origin": "https://untrusted.example",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "Content-Type",
        },
    )

    assert "Access-Control-Allow-Origin" not in response.headers


def test_cors_health_allows_configured_origin(cors_client):
    origin = "http://localhost:5500"
    response = cors_client.get("/health", headers={"Origin": origin})

    assert response.status_code == 200
    assert response.headers.get("Access-Control-Allow-Origin") == origin


@pytest.mark.parametrize("cors_allowed_origins", ["[]"])
def test_cors_empty_allowlist_omits_header(cors_client):
    response = cors_client.get(
        "/health", headers={"Origin": "http://localhost:5500"}
    )

    assert response.status_code == 200
    assert "Access-Control-Allow-Origin" not in response.headers
