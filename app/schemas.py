"""Pydantic request & response schemas for the EduTutor REST API."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str = Field(..., min_length=1, max_length=32000)


class ChatRequest(BaseModel):
    messages: list[ChatMessage] = Field(..., min_length=1, max_length=50)
    system_prompt: str | None = Field(
        default=None,
        max_length=8000,
        description="Optional system prompt prepended ahead of messages.",
    )
    model: str | None = Field(
        default=None,
        max_length=128,
        description="Optional model override (only honored if ALLOW_MODEL_OVERRIDE=true).",
    )
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_tokens: int = Field(default=1024, ge=1, le=8192)
    enable_thinking: bool = Field(
        default=False,
        description=(
            "Enable Qwen3 reasoning trace (set max_tokens >= 1536 when true). "
            "Keep false for faster interactive replies."
        ),
    )


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class ChatResponse(BaseModel):
    id: str
    model: str
    reply: str
    reasoning: str | None = None
    usage: TokenUsage | None = None
    latency_ms: float


class EmbedRequest(BaseModel):
    texts: list[str] = Field(..., min_length=1, max_length=64)
    model: str | None = Field(
        default=None,
        max_length=128,
        description=(
            "Optional embedding model override (only honored if ALLOW_MODEL_OVERRIDE=true)."
        ),
    )

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, values: list[str]) -> list[str]:
        cleaned: list[str] = []
        for idx, text in enumerate(values):
            stripped = text.strip()
            if not stripped:
                raise ValueError(f"texts[{idx}] must not be empty.")
            if len(stripped) > 16000:
                raise ValueError(f"texts[{idx}] exceeds max length of 16000 characters.")
            cleaned.append(stripped)
        return cleaned


class EmbedResponse(BaseModel):
    model: str
    dimensions: int
    embeddings: list[list[float]]
    latency_ms: float


class ModelsResponse(BaseModel):
    provider: str
    active_llm_model: str
    active_embedding_model: str
    allow_model_override: bool
    available_models: list[str]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    environment: str


class ReadinessResponse(BaseModel):
    status: Literal["ready", "degraded"]
    provider: str
    llm_model: str
    embedding_model: str
    upstream_reachable: bool
    models_ready: dict[str, bool]


# --- EduTutor Dual-Retrieval RAG & Persona Schemas ---

PipelineModeLiteral = Literal["M1", "M2", "M3", "M4", "M5"]


class PersonaInfo(BaseModel):
    persona_id: str
    display_name: str
    inspired_by_source: str = ""
    simulation_disclaimer: str = ""
    notation_preferences: dict[str, str] = Field(default_factory=dict)


class SubjectInfo(BaseModel):
    subject_id: str
    display_name: str
    display_name_vi: str
    tier: str
    evaluation_scope: str
    description: str
    knowledge_chunks_indexed: int
    persona_exemplars_indexed: int
    personas: list[PersonaInfo]


class SubjectsResponse(BaseModel):
    qdrant_ready: bool
    bootstrap_state: str = "ready"
    pedagogy_moves_indexed: int
    subjects: list[SubjectInfo]


class QueryAnalysisSchema(BaseModel):
    intent: str
    english_query: str
    topic_hint: str
    pedagogical_move: str
    needs_math_verification: bool


class CitationItem(BaseModel):
    cite_id: str
    chunk_id: str
    source_title: str
    chapter: str
    section: str
    page_start: int | None = None
    score: float
    snippet: str


class PersonaExemplarItem(BaseModel):
    exemplar_id: str
    persona_id: str
    intent: str
    notations_used: list[str]
    section: str
    score: float
    snippet: str


class VerificationSchema(BaseModel):
    groundedness_score: float | None = None
    is_grounded: bool | None = None
    citations_valid: bool = True
    cited_indices: list[int] = Field(default_factory=list)
    unsupported_claims: list[str] = Field(default_factory=list)
    math_verification_ran: bool = False
    math_verified: bool | None = None
    math_code: str | None = None
    math_output: str | None = None
    math_discrepancy: str | None = None


class TutorChatRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "subject_id": "machine_learning",
                    "persona_id": "ml_kilian_weinberger",
                    "question": (
                        "Trong SVM có siêu phẳng w = [3, 4], b = -1. "
                        "Tính khoảng cách lề hình học γ = 1 / ||w||_2."
                    ),
                    "pipeline_mode": "M5",
                    "temperature": 0.2,
                    "max_tokens": 500,
                    "enable_thinking": False,
                    "run_verification": True,
                }
            ]
        }
    )

    subject_id: str = Field(..., min_length=1, max_length=64)
    persona_id: str = Field(..., min_length=1, max_length=64)
    question: str = Field(..., min_length=2, max_length=4000)
    pipeline_mode: PipelineModeLiteral = Field(
        default="M5",
        description=(
            "Ablation mode: M1 (Baseline), M2 (Std RAG), M3 (+Persona), M4 (+Dual), M5 (Full)."
        ),
    )
    temperature: float = Field(default=0.3, ge=0.0, le=1.5)
    max_tokens: int = Field(default=2048, ge=64, le=8192)
    enable_thinking: bool = False
    run_verification: bool = True


class TutorChatResponse(BaseModel):
    subject_id: str
    persona_id: str
    persona_display_name: str
    simulation_disclaimer: str
    pipeline_mode: PipelineModeLiteral
    model: str
    answer: str
    reasoning: str | None = None
    query_analysis: QueryAnalysisSchema
    citations: list[CitationItem]
    persona_exemplars_used: list[PersonaExemplarItem]
    pedagogy_moves_used: list[str]
    verification: VerificationSchema | None = None
    latency_ms: dict[str, float]


class TutorCompareRequest(BaseModel):
    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "subject_id": "machine_learning",
                    "persona_ids": ["ml_andrew_ng", "ml_kilian_weinberger"],
                    "question": "Giải thích trực giác và cách thiết lập bài toán SVM.",
                    "pipeline_mode": "M5",
                    "temperature": 0.3,
                    "max_tokens": 450,
                    "run_verification": True,
                }
            ]
        }
    )

    subject_id: str = Field(..., min_length=1, max_length=64)
    persona_ids: list[str] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description=(
            "Two persona IDs to compare side-by-side (defaults to the subject's 2 personas)."
        ),
    )
    question: str = Field(..., min_length=2, max_length=4000)
    pipeline_mode: PipelineModeLiteral = "M5"
    temperature: float = Field(default=0.3, ge=0.0, le=1.5)
    max_tokens: int = Field(default=1600, ge=64, le=8192)
    run_verification: bool = True


class TutorCompareResponse(BaseModel):
    subject_id: str
    question: str
    pipeline_mode: PipelineModeLiteral
    query_analysis: QueryAnalysisSchema
    shared_citations: list[CitationItem]
    results: list[TutorChatResponse]


class TutorAdaptiveChatResponse(BaseModel):
    subject_id: str
    question: str
    pipeline_mode: PipelineModeLiteral
    mode: Literal["single", "dual"]
    has_curriculum_data: bool
    query_analysis: QueryAnalysisSchema
    shared_citations: list[CitationItem]
    options: list[TutorChatResponse]
