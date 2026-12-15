"""EduTutor FastAPI application factory & ASGI entrypoint."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from slowapi.errors import RateLimitExceeded

from app.config import Settings, get_settings
from app.rag.bootstrap import BootstrapStatus, run_cloud_bootstrap
from app.rag.pipeline import TutorPipeline
from app.rag.registry import SubjectRegistry
from app.rag.vector_store import DualVectorStore
from app.rate_limit import limiter, rate_limit_exceeded_handler
from app.routers import ai, evaluation, health, tutor
from app.services.llm_client import AIService
from app.services.telemetry import TelemetryStore

REPO_ROOT = Path(__file__).resolve().parents[1]


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def create_app(settings_override: Settings | None = None) -> FastAPI:
    """Build and configure the FastAPI application instance."""
    settings = settings_override or get_settings()
    _configure_logging(settings.log_level)
    logger = logging.getLogger("edututor.app")

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        ai_service = AIService(settings)
        registry = SubjectRegistry(repo_root=REPO_ROOT, subjects_dir=settings.subjects_dir)
        subject_collections = {
            sub.subject_id: sub.knowledge_collection for sub in registry.list_subjects()
        }
        qdrant_dir = (
            Path(settings.qdrant_path)
            if Path(settings.qdrant_path).is_absolute()
            else REPO_ROOT / settings.qdrant_path
        )
        needs_bootstrap = (
            settings.auto_bootstrap_data
            and not settings.qdrant_url.strip()
            and not (qdrant_dir / "bootstrap_ready.json").exists()
            and not (qdrant_dir / "meta.json").exists()
        )
        bootstrap_task: asyncio.Task | None = None

        if needs_bootstrap:
            # Keep Qdrant uninitialized until background bootstrap finishes to avoid file locks.
            vector_store = DualVectorStore(
                settings=settings.model_copy(update={"qdrant_path": str(qdrant_dir / "_pending")}),
                repo_root=REPO_ROOT,
                subject_collections={},
            )
            app.state.bootstrap_status = BootstrapStatus(state="running", stage="starting")
        else:
            vector_store = DualVectorStore(
                settings=settings,
                repo_root=REPO_ROOT,
                subject_collections=subject_collections,
            )
            app.state.bootstrap_status = BootstrapStatus(state="ready", stage="done")

        app.state.ai_service = ai_service
        app.state.vector_store = vector_store
        app.state.telemetry = TelemetryStore()
        app.state.tutor_pipeline = TutorPipeline(
            settings=settings,
            registry=registry,
            vector_store=vector_store,
            ai_service=ai_service,
        )
        if needs_bootstrap:
            bootstrap_task = asyncio.create_task(
                run_cloud_bootstrap(app, settings, registry, REPO_ROOT)
            )
        if settings.auth_enabled and not settings.valid_api_keys:
            logger.warning(
                "AUTH_ENABLED=true but APP_API_KEYS is empty! "
                "Protected routes will return HTTP 503 until keys are configured."
            )
        logger.info(
            "Starting %s (env=%s, provider=%s, llm=%s, embedding=%s, subjects=%d, qdrant_ready=%s)",
            settings.app_name,
            settings.app_env,
            settings.llm_provider,
            settings.llm_model,
            settings.embedding_model,
            len(registry.list_subjects()),
            vector_store.is_ready,
        )
        try:
            yield
        finally:
            if bootstrap_task is not None and not bootstrap_task.done():
                bootstrap_task.cancel()
            app.state.vector_store.close()
            await ai_service.aclose()
            logger.info("Shut down %s cleanly.", settings.app_name)

    app = FastAPI(
        title=settings.app_name,
        version="0.1.0",
        description=(
            "Backend REST API gateway for EduTutor. Keeps LLM provider keys strictly server-side "
            "and provides API-key auth, CORS, rate limiting, chat/streaming, and BGE-M3 embeddings."
        ),
        docs_url="/docs" if settings.docs_enabled else None,
        redoc_url="/redoc" if settings.docs_enabled else None,
        openapi_url="/openapi.json" if settings.docs_enabled else None,
        lifespan=lifespan,
    )

    if settings_override is not None:
        app.dependency_overrides[get_settings] = lambda: settings_override

    # Rate limiter state & 429 handler
    limiter.enabled = settings.rate_limit_enabled
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, rate_limit_exceeded_handler)

    # CORS configuration (avoid insecure wildcard + credentials combination)
    origins = settings.cors_origins_list
    allow_credentials = settings.cors_allow_credentials
    if allow_credentials and "*" in origins:
        logger.warning(
            "CORS_ALLOW_CREDENTIALS=true cannot be combined with '*'; disabling credentials."
        )
        allow_credentials = False

    app.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=allow_credentials,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type", "X-API-Key", "X-Request-ID"],
        expose_headers=[
            "X-Request-ID",
            "X-RateLimit-Limit",
            "X-RateLimit-Remaining",
            "Retry-After",
        ],
    )

    @app.middleware("http")
    async def request_context_and_security_headers(request: Request, call_next):
        request_id = request.headers.get("X-Request-ID") or uuid.uuid4().hex[:12]
        started = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)

        response.headers["X-Request-ID"] = request_id
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        if request.url.path.startswith("/api/"):
            response.headers.setdefault("Cache-Control", "no-store")

        logger.info(
            "req_id=%s method=%s path=%s status=%s elapsed_ms=%.2f",
            request_id,
            request.method,
            request.url.path,
            response.status_code,
            elapsed_ms,
        )
        return response

    app.include_router(health.router)
    app.include_router(ai.router)
    app.include_router(tutor.router)
    app.include_router(evaluation.router)

    frontend_dir = REPO_ROOT / "frontend"
    if frontend_dir.exists():
        app.mount("/static", StaticFiles(directory=str(frontend_dir)), name="static")

        @app.get("/", include_in_schema=False)
        async def serve_frontend():
            return FileResponse(frontend_dir / "index.html")

    return app


app = create_app()
