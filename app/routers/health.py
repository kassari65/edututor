"""Liveness and readiness endpoints (public for Docker / Cloud load balancers)."""

from fastapi import APIRouter, Depends, Request, Response, status

from app.config import Settings, get_settings
from app.schemas import HealthResponse, ReadinessResponse
from app.services.llm_client import AIService

router = APIRouter(tags=["Health"])


def get_ai_service(request: Request) -> AIService:
    return request.app.state.ai_service


@router.get("/health", response_model=HealthResponse)
async def health_check(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Fast liveness probe."""
    return HealthResponse(
        status="ok",
        service=settings.app_name,
        environment=settings.app_env,
    )


@router.get("/health/ready", response_model=ReadinessResponse)
async def readiness_check(
    response: Response,
    settings: Settings = Depends(get_settings),
    ai_service: AIService = Depends(get_ai_service),
) -> ReadinessResponse:
    """Readiness probe verifying upstream AI server and configured models."""
    reachable, models_ready = await ai_service.check_readiness()
    all_ready = reachable and all(models_ready.values())
    if not all_ready:
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    return ReadinessResponse(
        status="ready" if all_ready else "degraded",
        provider=settings.llm_provider,
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
        upstream_reachable=reachable,
        models_ready=models_ready,
    )
