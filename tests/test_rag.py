"""Unit tests for Dual-Retrieval RAG, AST Math Sandbox, Prompt Builder, and /api/v1/tutor."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient
from pydantic import SecretStr

from app.config import Settings
from app.main import REPO_ROOT, create_app
from app.rag.pipeline import TutorPipeline
from app.rag.prompt_builder import build_dynamic_prompt
from app.rag.query_analyzer import heuristic_analyze
from app.rag.registry import SubjectRegistry
from app.rag.reranker import rerank_persona_exemplars, rrf_fuse_knowledge
from app.rag.vector_store import RetrievedChunk
from app.rag.verifier import execute_safe_math_code, validate_safe_math_ast
from app.schemas import ChatRequest, ChatResponse, EmbedRequest, EmbedResponse, TokenUsage
from app.services.llm_client import AIService


class FakeRAGVectorStore:
    is_ready = True

    def close(self) -> None:
        return None

    def collection_count(self, collection_name: str) -> int:
        return 100

    def search_knowledge_dense(self, collection_name, query_vector, top_k=16, topic_filter=None):
        return [
            RetrievedChunk(
                item_id="ml_c1",
                content="In SVM, the geometric margin is gamma = 1 / ||w||_2.",
                score=0.91,
                channel="dense",
                metadata={
                    "source_title": "Stanford CS229",
                    "chapter": "Support vector machines",
                    "section": "Functional and geometric margins",
                    "page_start": 63,
                    "has_formula": True,
                    "topic_tags": ["svm"],
                },
            )
        ]

    def search_knowledge_bm25(self, subject_id, query_text, top_k=16):
        return [
            RetrievedChunk(
                item_id="ml_c2",
                content="We define h(x) = sign(w^T x + b) with labels y_i in {-1, +1}.",
                score=5.4,
                channel="bm25",
                metadata={
                    "source_title": "Cornell CS4780",
                    "chapter": "Lecture 9: SVM",
                    "section": "Margin",
                    "page_start": None,
                    "has_formula": True,
                    "topic_tags": ["svm"],
                },
            )
        ]

    def search_persona_exemplars(
        self, collection_name, query_vector, persona_id, top_k=10, preferred_intents=None
    ):
        return [
            RetrievedChunk(
                item_id=f"ex_{persona_id}_1",
                content=f"Exemplar teaching style for {persona_id} explaining SVM margin.",
                score=0.88,
                channel="persona",
                metadata={
                    "persona_id": persona_id,
                    "intent": "derivation",
                    "notations_used": ["w_b_hyperplane", "margin_gamma"],
                    "style_score": 8.0,
                    "source_ref": {"section": "SVM Margin"},
                },
            )
        ]

    def search_pedagogy_moves(self, query_vector, move_types, top_k=2):
        return [
            RetrievedChunk(
                item_id="md_1",
                content="What is the first constraint we need to satisfy for every training point?",
                score=0.82,
                channel="pedagogy",
                metadata={
                    "move_type": "focus",
                    "student_utterance": "I don't know how to start.",
                },
            )
        ]


class FakeRAGAIService(AIService):
    def __init__(self, settings: Settings) -> None:
        self._settings = settings

    async def aclose(self) -> None:
        return None

    async def embed(self, req: EmbedRequest) -> EmbedResponse:
        return EmbedResponse(
            model="bge-m3",
            dimensions=4,
            embeddings=[[0.2, 0.4, 0.6, 0.8] for _ in req.texts],
            latency_ms=2.0,
        )

    async def chat(self, req: ChatRequest) -> ChatResponse:
        user_text = req.messages[-1].content
        sys_text = req.system_prompt or ""
        if "query analyzer" in sys_text.lower():
            reply = json.dumps(
                {
                    "intent": "calculation" if "w = [3, 4]" in user_text else "concept",
                    "english_query": "SVM geometric margin hyperplane",
                    "topic_hint": "svm",
                    "needs_math_verification": "w = [3, 4]" in user_text,
                }
            )
        elif "check whether the ai tutor answer is grounded" in user_text.lower():
            reply = json.dumps(
                {"groundedness_score": 0.95, "is_grounded": True, "unsupported_claims": []}
            )
        elif "output only python code" in user_text.lower():
            reply = (
                "```python\n"
                "import json, math\n"
                "gamma = round(1 / math.hypot(3, 4), 4)\n"
                "print(json.dumps({'gamma': gamma}))\n"
                "```"
            )
        else:
            reply = "Khoảng cách lề hình học SVM là γ = 1 / ||w||_2 = 0.2 [S1]."
        return ChatResponse(
            id="chat-test",
            model="qwen3:8b",
            reply=reply,
            reasoning=None,
            usage=TokenUsage(prompt_tokens=20, completion_tokens=15, total_tokens=35),
            latency_ms=5.0,
        )


def test_math_ast_sandbox_blocks_dangerous_code():
    bad_snippets = [
        "import os\nos.system('ls')",
        "import subprocess\nsubprocess.run(['id'])",
        "open('/etc/passwd').read()",
        "__import__('os').listdir('.')",
        "().__class__.__bases__",
        "eval('1+1')",
    ]
    for snippet in bad_snippets:
        ok, reason = validate_safe_math_ast(snippet)
        assert not ok, f"Should have blocked: {snippet}"
        assert reason


def test_math_ast_sandbox_executes_safe_numpy_and_sympy():
    code = (
        "import json, math, numpy as np\n"
        "w = np.array([3.0, 4.0])\n"
        "gamma = round(float(1.0 / np.linalg.norm(w)), 4)\n"
        "print(json.dumps({'gamma': gamma}))\n"
    )
    ok, stdout = execute_safe_math_code(code, timeout_seconds=8.0)
    assert ok, stdout
    assert json.loads(stdout) == {"gamma": 0.2}

    # Verify LaTeX & plain fraction alignment (e.g. \frac{1}{5} == 0.2)
    from app.rag.verifier import _check_numeric_alignment

    aligned, disc = _check_numeric_alignment(
        r"Kết quả $\gamma = \frac{1}{5}$ và độ rộng $2/5$.",
        '{"gamma": 0.2, "margin": 0.4}',
    )
    assert aligned is True and disc is None


def test_gemini_model_name_matching():
    from app.services.llm_client import _model_matches

    available = {"models/gemini-2.5-flash", "models/gemini-embedding-001", "bge-m3:latest"}
    assert _model_matches("gemini-2.5-flash", available) is True
    assert _model_matches("gemini-embedding-001", available) is True
    assert _model_matches("bge-m3", available) is True
    assert _model_matches("nonexistent-model", available) is False


def test_separate_rrf_and_persona_reranking():
    dense = [RetrievedChunk("c1", "SVM margin", 0.9, "dense", {"chapter": "SVM", "section": "M"})]
    bm25 = [
        RetrievedChunk("c2", "Kernel trick", 4.5, "bm25", {"chapter": "Kernels", "section": ""})
    ]
    fused = rrf_fuse_knowledge(dense, bm25)
    assert {c.item_id for c in fused} == {"c1", "c2"}

    analysis = heuristic_analyze("Chứng minh lề hình học SVM")
    ex = [
        RetrievedChunk(
            "ex1",
            "Setting: hyperplane w^T x + b = 0",
            0.85,
            "persona",
            {"persona_id": "ml_kilian_weinberger", "intent": "derivation", "style_score": 8.0},
        )
    ]
    reranked_ex = rerank_persona_exemplars(
        ex, analysis, {"notation_preferences": {"parameters": "w, b"}}, top_k=1
    )
    assert len(reranked_ex) == 1
    assert reranked_ex[0].channel == "persona_reranked"


def test_dynamic_prompt_modes_m1_vs_m5():
    analysis = heuristic_analyze("Gợi ý giúp em bước đầu giải SVM, đừng giải hết nhé")
    assert analysis.intent == "hint"

    sys_m1, _ = build_dynamic_prompt(
        subject_name="Machine Learning",
        analysis=analysis,
        persona_profile=None,
        knowledge_chunks=[],
        persona_exemplars=[],
        pedagogy_moves=[],
        use_rag=False,
        use_persona_profile=False,
        use_persona_retrieval=False,
        use_pedagogy=False,
    )
    assert "HỒ SƠ GIẢNG VIÊN" not in sys_m1

    sys_m5, user_m5 = build_dynamic_prompt(
        subject_name="Machine Learning",
        analysis=analysis,
        persona_profile={"display_name": "CS4780 Style", "problem_solving_order": ["Setting"]},
        knowledge_chunks=[RetrievedChunk("c1", "SVM content", 0.9, "hybrid", {})],
        persona_exemplars=[
            RetrievedChunk("e1", "Exemplar", 0.8, "persona", {"intent": "intuition"})
        ],
        pedagogy_moves=[
            RetrievedChunk(
                "m1", "What is the constraint?", 0.8, "pedagogy", {"move_type": "focus"}
            )
        ],
        use_rag=True,
        use_persona_profile=True,
        use_persona_retrieval=True,
        use_pedagogy=True,
    )
    assert "HỒ SƠ GIẢNG VIÊN" in sys_m5
    assert "KHÔNG ĐƯA ĐÁP ÁN CUỐI" in sys_m5
    assert "TEACHING EXEMPLARS" in user_m5
    assert "[S1]" in user_m5


def test_tutor_endpoints_auth_chat_and_compare(tmp_path: Path):
    settings = Settings(
        app_env="test",
        auth_enabled=True,
        app_api_keys=SecretStr("tutor-test-key"),
        qdrant_path=str(tmp_path / "empty_qdrant"),
        rate_limit_enabled=False,
    )
    app = create_app(settings_override=settings)
    with TestClient(app) as client:
        fake_ai = FakeRAGAIService(settings)
        fake_store = FakeRAGVectorStore()
        registry = SubjectRegistry(repo_root=REPO_ROOT, subjects_dir="subjects")
        app.state.ai_service = fake_ai
        app.state.vector_store = fake_store
        app.state.tutor_pipeline = TutorPipeline(settings, registry, fake_store, fake_ai)

        # Auth required
        assert client.get("/api/v1/tutor/subjects").status_code == 401

        headers = {"X-API-Key": "tutor-test-key"}
        r_sub = client.get("/api/v1/tutor/subjects", headers=headers)
        assert r_sub.status_code == 200
        sub_ids = [s["subject_id"] for s in r_sub.json()["subjects"]]
        assert sub_ids == ["machine_learning", "deep_learning", "nlp_llm"]

        # Chat with Math Verification
        r_chat = client.post(
            "/api/v1/tutor/chat",
            headers=headers,
            json={
                "subject_id": "machine_learning",
                "persona_id": "ml_andrew_ng",
                "question": "Với w = [3, 4], tính lề hình học γ = 1 / ||w||_2.",
                "pipeline_mode": "M5",
            },
        )
        assert r_chat.status_code == 200, r_chat.text
        data = r_chat.json()
        assert data["verification"]["math_verification_ran"] is True
        assert data["verification"]["math_verified"] is True
        assert len(data["citations"]) >= 1
        assert data["persona_exemplars_used"][0]["persona_id"] == "ml_andrew_ng"

        # Compare two personas on identical Knowledge Context
        r_cmp = client.post(
            "/api/v1/tutor/compare",
            headers=headers,
            json={
                "subject_id": "machine_learning",
                "question": "Giải thích lề hình học SVM.",
                "pipeline_mode": "M5",
            },
        )
        assert r_cmp.status_code == 200, r_cmp.text
        cmp_data = r_cmp.json()
        assert len(cmp_data["results"]) == 2
        assert {r["persona_id"] for r in cmp_data["results"]} == {
            "ml_andrew_ng",
            "ml_kilian_weinberger",
        }

        # Unknown subject returns 404
        r_404 = client.post(
            "/api/v1/tutor/chat",
            headers=headers,
            json={
                "subject_id": "nonexistent",
                "persona_id": "x",
                "question": "Hello",
            },
        )
        assert r_404.status_code == 404
