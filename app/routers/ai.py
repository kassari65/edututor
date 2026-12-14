"""Protected AI REST endpoints for the EduTutor frontend & RAG pipeline."""

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from fastapi.responses import StreamingResponse

from app.config import Settings, get_settings
from app.rate_limit import limiter
from app.schemas import ChatRequest, ChatResponse, EmbedRequest, EmbedResponse, ModelsResponse
from app.security import verify_api_key
from app.services.llm_client import AIService, UpstreamAIError

router = APIRouter(
    prefix="/api/v1",
    tags=["AI"],
    dependencies=[Depends(verify_api_key)],
)


def get_ai_service(request: Request) -> AIService:
    return request.app.state.ai_service


def _chat_limit() -> str:
    return get_settings().rate_limit_chat


def _embed_limit() -> str:
    return get_settings().rate_limit_embed


def _default_limit() -> str:
    return get_settings().rate_limit_default


@router.get("/models", response_model=ModelsResponse)
@limiter.limit(_default_limit)
async def list_models(
    request: Request,
    response: Response,
    settings: Settings = Depends(get_settings),
    ai_service: AIService = Depends(get_ai_service),
) -> ModelsResponse:
    """Return active backend-configured models and available upstream models."""
    available = await ai_service.list_available_models()
    return ModelsResponse(
        provider=settings.llm_provider,
        active_llm_model=settings.llm_model,
        active_embedding_model=settings.embedding_model,
        allow_model_override=settings.allow_model_override,
        available_models=available,
    )


@router.post("/chat", response_model=ChatResponse)
@limiter.limit(_chat_limit)
async def chat_completion(
    request: Request,
    response: Response,
    payload: ChatRequest,
    ai_service: AIService = Depends(get_ai_service),
) -> ChatResponse:
    """Generate a non-streaming response from the configured LLM (Qwen3 8B by default)."""
    try:
        return await ai_service.chat(payload)
    except UpstreamAIError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post("/chat/stream")
@limiter.limit(_chat_limit)
async def chat_completion_stream(
    request: Request,
    payload: ChatRequest,
    ai_service: AIService = Depends(get_ai_service),
) -> StreamingResponse:
    """Stream LLM tokens over Server-Sent Events (SSE) for responsive web UIs."""
    # Validate model override up front before opening the SSE stream.
    try:
        ai_service.resolve_llm_model(payload.model)
    except UpstreamAIError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc

    return StreamingResponse(
        ai_service.chat_stream(payload),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/embeddings", response_model=EmbedResponse)
@limiter.limit(_embed_limit)
async def create_embeddings(
    request: Request,
    response: Response,
    payload: EmbedRequest,
    ai_service: AIService = Depends(get_ai_service),
) -> EmbedResponse:
    """Generate dense vector embeddings (BGE-M3 by default) for RAG indexing & retrieval."""
    try:
        return await ai_service.embed(payload)
    except UpstreamAIError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
