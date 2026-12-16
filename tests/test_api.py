"""Automated tests for authentication, CORS, rate limiting, and AI endpoints."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings
from app.main import create_app
from app.rag.pipeline import has_relevant_curriculum_data
from app.rag.query_analyzer import _detect_vietnamese, heuristic_analyze
from app.rag.vector_store import RetrievedChunk
from app.schemas import ChatRequest, ChatResponse, EmbedRequest, EmbedResponse, TokenUsage
from app.services.llm_client import (
    AIService,
    UpstreamAIError,
    _split_think_tags,
    sort_embedding_data,
)


class FakeAIService(AIService):
    """In-memory stub avoiding network calls during unit tests."""

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self.fail_with: UpstreamAIError | None = None

    async def aclose(self) -> None:
        return None

    async def chat(self, req: ChatRequest) -> ChatResponse:
        model = self.resolve_llm_model(req.model)
        if self.fail_with:
            raise self.fail_with
        last_msg = req.messages[-1].content
        return ChatResponse(
            id="chatcmpl-test",
            model=model,
            reply=f"Echo: {last_msg}",
            reasoning="Step 1: analyze" if req.enable_thinking else None,
            usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            latency_ms=12.3,
        )

    async def chat_stream(self, req: ChatRequest) -> AsyncIterator[str]:
        model = self.resolve_llm_model(req.model)
        yield f"event: delta\ndata: {json.dumps({'content': 'Xin '})}\n\n"
        yield f"event: delta\ndata: {json.dumps({'content': 'chào!'})}\n\n"
        yield f"event: done\ndata: {json.dumps({'model': model, 'latency_ms': 9.5})}\n\n"

    async def embed(self, req: EmbedRequest) -> EmbedResponse:
        model = self.resolve_embedding_model(req.model)
        if self.fail_with:
            raise self.fail_with
        vectors = [[0.1, 0.2, 0.3, 0.4] for _ in req.texts]
        return EmbedResponse(
            model=model,
            dimensions=4,
            embeddings=vectors,
            latency_ms=4.2,
        )

    async def list_available_models(self) -> list[str]:
        return ["bge-m3:latest", "qwen3:8b"]

    async def check_readiness(self) -> tuple[bool, dict[str, bool]]:
        return True, {"qwen3:8b": True, "bge-m3": True}


def _make_settings(**overrides) -> Settings:
    defaults = {
        "app_env": "test",
        "auth_enabled": True,
        "app_api_keys": SecretStr("test-secret-key-1,test-secret-key-2"),
        "cors_allow_origins": "http://localhost:5173,https://demo.edututor.vn",
        "rate_limit_enabled": True,
        "rate_limit_default": "100/minute",
        "rate_limit_chat": "100/minute",
        "rate_limit_embed": "100/minute",
        "llm_provider": "ollama",
        "llm_base_url": "http://127.0.0.1:11434/v1",
        "llm_api_key": SecretStr("super-secret-upstream-key"),
        "llm_model": "qwen3:8b",
        "embedding_model": "bge-m3",
        "allow_model_override": False,
        "qdrant_path": "/tmp/edututor_unit_test_qdrant_unused",
    }
    defaults.update(overrides)
    return Settings(**defaults)


@pytest.fixture
def client():
    settings = _make_settings()
    app = create_app(settings_override=settings)
    with TestClient(app) as test_client:
        app.state.ai_service = FakeAIService(settings)
        yield test_client


def test_health_and_readiness_are_public(client: TestClient):
    ui = client.get("/")
    assert ui.status_code == 200
    assert "EduTutor" in ui.text

    js = client.get("/static/app.js")
    assert js.status_code == 200

    res = client.get("/health")
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert res.headers["X-Content-Type-Options"] == "nosniff"

    ready = client.get("/health/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ready"
    assert body["models_ready"] == {"qwen3:8b": True, "bge-m3": True}


def test_auth_rejects_missing_or_wrong_key(client: TestClient):
    payload = {"messages": [{"role": "user", "content": "Hello"}]}

    r_missing = client.post("/api/v1/chat", json=payload)
    assert r_missing.status_code == 401

    r_wrong = client.post("/api/v1/chat", json=payload, headers={"X-API-Key": "wrong"})
    assert r_wrong.status_code == 401


def test_auth_accepts_x_api_key_and_bearer(client: TestClient):
    payload = {"messages": [{"role": "user", "content": "Mạng Hopfield là gì?"}]}

    r1 = client.post("/api/v1/chat", json=payload, headers={"X-API-Key": "test-secret-key-1"})
    assert r1.status_code == 200
    assert r1.json()["reply"] == "Echo: Mạng Hopfield là gì?"
    assert r1.json()["reasoning"] is None
    assert "super-secret-upstream-key" not in r1.text

    r2 = client.post(
        "/api/v1/chat",
        json={**payload, "enable_thinking": True},
        headers={"Authorization": "Bearer test-secret-key-2"},
    )
    assert r2.status_code == 200
    assert r2.json()["reasoning"] == "Step 1: analyze"


def test_fail_closed_when_auth_enabled_but_no_keys():
    settings = _make_settings(app_api_keys=SecretStr(""))
    app = create_app(settings_override=settings)
    with TestClient(app) as test_client:
        app.state.ai_service = FakeAIService(settings)
        res = test_client.get("/api/v1/models", headers={"X-API-Key": "anything"})
        assert res.status_code == 503


def test_chat_stream_sse(client: TestClient):
    payload = {"messages": [{"role": "user", "content": "Chào trợ giảng"}]}
    with client.stream(
        "POST",
        "/api/v1/chat/stream",
        json=payload,
        headers={"X-API-Key": "test-secret-key-1"},
    ) as resp:
        assert resp.status_code == 200
        assert "text/event-stream" in resp.headers["content-type"]
        body = "".join(resp.iter_text())
        assert "event: delta" in body
        assert "Xin " in body
        assert "event: done" in body


def test_embeddings_endpoint(client: TestClient):
    res = client.post(
        "/api/v1/embeddings",
        json={"texts": ["Mạng Hopfield", "Suy diễn mờ"]},
        headers={"X-API-Key": "test-secret-key-1"},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["model"] == "bge-m3"
    assert data["dimensions"] == 4
    assert len(data["embeddings"]) == 2


def test_model_override_blocked_by_default(client: TestClient):
    res = client.post(
        "/api/v1/chat",
        json={"model": "some-other-model", "messages": [{"role": "user", "content": "Hi"}]},
        headers={"X-API-Key": "test-secret-key-1"},
    )
    assert res.status_code == 400


def test_cors_allows_configured_origin_and_blocks_unknown(client: TestClient):
    ok = client.options(
        "/api/v1/chat",
        headers={
            "Origin": "https://demo.edututor.vn",
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "X-API-Key,Content-Type",
        },
    )
    assert ok.status_code == 200
    assert ok.headers.get("access-control-allow-origin") == "https://demo.edututor.vn"

    denied = client.options(
        "/api/v1/chat",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in denied.headers


def test_rate_limiting_returns_429(monkeypatch: pytest.MonkeyPatch):
    settings = _make_settings(rate_limit_chat="2/minute")
    monkeypatch.setattr("app.routers.ai.get_settings", lambda: settings)
    app = create_app(settings_override=settings)
    with TestClient(app) as test_client:
        app.state.ai_service = FakeAIService(settings)
        headers = {"X-API-Key": "test-secret-key-2"}
        payload = {"messages": [{"role": "user", "content": "ping"}]}

        assert test_client.post("/api/v1/chat", json=payload, headers=headers).status_code == 200
        assert test_client.post("/api/v1/chat", json=payload, headers=headers).status_code == 200
        r3 = test_client.post("/api/v1/chat", json=payload, headers=headers)
        assert r3.status_code == 429
        assert "Rate limit exceeded" in r3.json()["detail"]


def test_upstream_errors_are_sanitized(client: TestClient):
    client.app.state.ai_service.fail_with = UpstreamAIError(
        502, "Upstream AI service error (HTTP 500)."
    )
    res = client.post(
        "/api/v1/chat",
        json={"messages": [{"role": "user", "content": "Hi"}]},
        headers={"X-API-Key": "test-secret-key-1"},
    )
    assert res.status_code == 502
    assert "super-secret-upstream-key" not in res.text


def test_split_think_tags():
    reply, reasoning = _split_think_tags("<think>Tính ma trận W</think>\nKết quả là 1.")
    assert reply == "Kết quả là 1."
    assert reasoning == "Tính ma trận W"


def test_sort_embedding_data_handles_gemini_none_index():
    class _Item:
        def __init__(self, index: int | None, embedding: list[float]) -> None:
            self.index = index
            self.embedding = embedding

    # Gemini omits protobuf3 default `"index": 0`, producing None for index 0
    gemini_batch = [_Item(None, [0.0]), _Item(1, [1.0]), _Item(2, [2.0])]
    assert [x.embedding for x in sort_embedding_data(gemini_batch)] == [[0.0], [1.0], [2.0]]

    # Out-of-order response with omitted index 0
    unordered = [_Item(2, [2.0]), _Item(None, [0.0]), _Item(1, [1.0])]
    assert [x.embedding for x in sort_embedding_data(unordered)] == [[0.0], [1.0], [2.0]]

    # Provider returning None for every item preserves original order
    all_none = [_Item(None, [10.0]), _Item(None, [20.0])]
    assert [x.embedding for x in sort_embedding_data(all_none)] == [[10.0], [20.0]]


def test_eval_summary_and_live_telemetry(client: TestClient):
    headers = {"X-API-Key": "test-secret-key-1"}
    res = client.get("/api/v1/eval/summary", headers=headers)
    assert res.status_code == 200
    body = res.json()
    assert body["dataset_summary"]["total_questions"] == 60
    assert body["dataset_summary"]["numeric_ground_truth_questions"] == 22
    assert body["live_telemetry"]["total_requests"] == 0

    # Record synthetic telemetry directly and verify percentile/summary aggregation
    telemetry = client.app.state.telemetry
    telemetry.record(
        endpoint="/api/v1/tutor/chat",
        subject_id="machine_learning",
        persona_id="ml_andrew_ng",
        pipeline_mode="M5",
        intent="calculation",
        status="ok",
        total_ms=1800.0,
        retrieval_ms=220.0,
        generation_ms=1200.0,
        completion_tokens=120,
        groundedness_score=0.92,
        citations_count=3,
        citations_valid=True,
        math_verified=True,
    )
    telemetry.record(
        endpoint="/api/v1/tutor/chat",
        subject_id="deep_learning",
        persona_id="dl_karpathy_cs231n",
        pipeline_mode="M5",
        intent="concept",
        status="ok",
        total_ms=3400.0,
        retrieval_ms=300.0,
        generation_ms=2600.0,
        completion_tokens=260,
        groundedness_score=0.88,
        citations_count=4,
        citations_valid=True,
    )

    res2 = client.get("/api/v1/eval/summary", headers=headers)
    assert res2.status_code == 200
    live = res2.json()["live_telemetry"]
    assert live["total_requests"] == 2
    assert live["error_rate"] == 0.0
    assert live["avg_groundedness"] == 0.9
    assert live["math_pass_rate"] == 1.0
    assert live["latency_percentiles_ms"]["p50"] == 2600.0
    assert len(live["recent_events"]) == 2


def test_vietnamese_detection_and_scope():
    # Pure arithmetic, symbols, and unaccented Vietnamese must default to Vietnamese
    assert _detect_vietnamese("1+1=2") is True
    assert _detect_vietnamese("2 * 5 = ?") is True
    assert _detect_vietnamese("SVM") is True
    assert _detect_vietnamese("svm la gi") is True
    assert _detect_vietnamese("giai thich dum em graident desent vs sgd khac j nhau z") is True
    assert _detect_vietnamese("Phân biệt functional margin và geometric margin") is True

    # Genuine English prose remains English
    assert _detect_vietnamese("What is functional margin in SVM?") is False
    assert _detect_vietnamese("Explain backpropagation in CNN") is False

    # Pure arithmetic & greetings are out of curriculum scope
    qa_arith = heuristic_analyze("1+1=2")
    assert qa_arith.is_vietnamese is True
    assert qa_arith.in_subject_scope is False

    qa_svm = heuristic_analyze("Phân biệt functional margin và geometric margin trong SVM")
    assert qa_svm.is_vietnamese is True
    assert qa_svm.in_subject_scope is True


def test_has_relevant_curriculum_data_thresholds():
    in_scope = heuristic_analyze("Phân biệt functional margin và geometric margin trong SVM")
    out_scope = heuristic_analyze("1+1=2")
    strong_bm25 = RetrievedChunk(
        item_id="ml_1", content="Functional margin", score=0.9, channel="hybrid",
        metadata={"bm25_score": 12.4},
    )
    weak_noise = RetrievedChunk(
        item_id="ml_2", content="Unrelated snippet", score=0.2, channel="hybrid",
        metadata={"bm25_score": 1.1, "dense_score": 0.28},
    )
    strong_dense = RetrievedChunk(
        item_id="ml_3", content="SVM geometric margin", score=0.8, channel="hybrid",
        metadata={"dense_score": 0.68},
    )

    assert has_relevant_curriculum_data(out_scope, [strong_bm25]) is False
    assert has_relevant_curriculum_data(in_scope, []) is False
    assert has_relevant_curriculum_data(in_scope, [weak_noise]) is False
    assert has_relevant_curriculum_data(in_scope, [strong_bm25]) is True
    assert has_relevant_curriculum_data(in_scope, [strong_dense]) is True


def test_adaptive_chat_single_vs_dual(client: TestClient, monkeypatch: pytest.MonkeyPatch):
    headers = {"X-API-Key": "test-secret-key-1"}
    pipeline = client.app.state.tutor_pipeline
    pipeline._ai = client.app.state.ai_service

    # 1. Out-of-curriculum arithmetic -> single Vietnamese response, no citations, no dual choice
    res_single = client.post(
        "/api/v1/tutor/chat/adaptive",
        json={
            "subject_id": "machine_learning",
            "persona_id": "ml_andrew_ng",
            "question": "1+1=2",
        },
        headers=headers,
    )
    assert res_single.status_code == 200
    body_single = res_single.json()
    assert body_single["mode"] == "single"
    assert body_single["has_curriculum_data"] is False
    assert len(body_single["options"]) == 1
    assert body_single["shared_citations"] == []

    # 2. In-curriculum question with strong retrieved textbook chunks -> dual lecturer options
    strong_chunk = RetrievedChunk(
        item_id="cs229_svm_01",
        content="Functional margin is y(w^T x + b), geometric margin is y(w^T x + b)/||w||.",
        score=0.92,
        channel="bm25",
        metadata={
            "source_title": "Stanford CS229",
            "chapter": "SVM",
            "section": "Margins",
            "bm25_score": 18.5,
        },
    )
    monkeypatch.setattr(
        pipeline.store,
        "search_knowledge_bm25",
        lambda *args, **kwargs: [strong_chunk],
    )
    res_dual = client.post(
        "/api/v1/tutor/chat/adaptive",
        json={
            "subject_id": "machine_learning",
            "persona_id": "ml_andrew_ng",
            "question": "Phân biệt functional margin và geometric margin trong SVM",
        },
        headers=headers,
    )
    assert res_dual.status_code == 200
    body_dual = res_dual.json()
    assert body_dual["mode"] == "dual"
    assert body_dual["has_curriculum_data"] is True
    assert len(body_dual["options"]) == 2
    assert body_dual["options"][0]["persona_id"] == "ml_andrew_ng"
    assert body_dual["options"][1]["persona_id"] == "ml_kilian_weinberger"
    assert len(body_dual["shared_citations"]) == 1
