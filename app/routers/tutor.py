"""Protected EduTutor RAG endpoints (/api/v1/tutor/subjects, /chat, /compare)."""

from __future__ import annotations

import time

from fastapi import APIRouter, Depends, HTTPException, Request, Response

from app.config import get_settings
from app.rag.pipeline import TutorPipeline, TutorRunOutput
from app.rag.vector_store import PEDAGOGY_COLLECTION, RetrievedChunk
from app.rate_limit import limiter
from app.schemas import (
    CitationItem,
    PersonaExemplarItem,
    PersonaInfo,
    QueryAnalysisSchema,
    SubjectInfo,
    SubjectsResponse,
    TutorAdaptiveChatResponse,
    TutorChatRequest,
    TutorChatResponse,
    TutorCompareRequest,
    TutorCompareResponse,
    VerificationSchema,
)
from app.security import verify_api_key
from app.services.llm_client import UpstreamAIError

router = APIRouter(
    prefix="/api/v1/tutor",
    tags=["EduTutor RAG"],
    dependencies=[Depends(verify_api_key)],
)


def get_tutor_pipeline(request: Request) -> TutorPipeline:
    return request.app.state.tutor_pipeline


def _chat_limit() -> str:
    return get_settings().rate_limit_chat


def _default_limit() -> str:
    return get_settings().rate_limit_default


def _to_citations(chunks: list[RetrievedChunk]) -> list[CitationItem]:
    items: list[CitationItem] = []
    for idx, c in enumerate(chunks, start=1):
        items.append(
            CitationItem(
                cite_id=f"S{idx}",
                chunk_id=c.item_id,
                source_title=str(c.metadata.get("source_title", c.metadata.get("source_id", ""))),
                chapter=str(c.metadata.get("chapter", "")),
                section=str(c.metadata.get("section", "")),
                page_start=c.metadata.get("page_start"),
                score=round(c.score, 4),
                snippet=c.content[:320],
            )
        )
    return items


def _to_exemplars(exemplars: list[RetrievedChunk]) -> list[PersonaExemplarItem]:
    items: list[PersonaExemplarItem] = []
    for ex in exemplars:
        ref = ex.metadata.get("source_ref", {})
        items.append(
            PersonaExemplarItem(
                exemplar_id=ex.item_id,
                persona_id=str(ex.metadata.get("persona_id", "")),
                intent=str(ex.metadata.get("intent", "")),
                notations_used=list(ex.metadata.get("notations_used", [])),
                section=str(ref.get("section", "")),
                score=round(ex.score, 4),
                snippet=ex.content[:260],
            )
        )
    return items


def _to_chat_response(out: TutorRunOutput) -> TutorChatResponse:
    ver = None
    if out.verification is not None:
        v = out.verification
        ver = VerificationSchema(
            groundedness_score=v.groundedness_score,
            is_grounded=v.is_grounded,
            citations_valid=v.citations_valid,
            cited_indices=v.cited_indices,
            unsupported_claims=v.unsupported_claims,
            math_verification_ran=v.math_verification_ran,
            math_verified=v.math_verified,
            math_code=v.math_code,
            math_output=v.math_output,
            math_discrepancy=v.math_discrepancy,
        )

    qa = out.query_analysis
    return TutorChatResponse(
        subject_id=out.subject_id,
        persona_id=out.persona_id,
        persona_display_name=out.persona_display_name,
        simulation_disclaimer=out.simulation_disclaimer,
        pipeline_mode=out.pipeline_mode,
        model=out.model,
        answer=out.answer,
        reasoning=out.reasoning,
        query_analysis=QueryAnalysisSchema(
            intent=qa.intent,
            english_query=qa.english_query,
            topic_hint=qa.topic_hint,
            pedagogical_move=qa.pedagogical_move,
            needs_math_verification=qa.needs_math_verification,
        ),
        citations=_to_citations(out.knowledge_chunks),
        persona_exemplars_used=_to_exemplars(out.persona_exemplars),
        pedagogy_moves_used=[
            f"{m.metadata.get('move_type', 'move')}: {m.content[:140]}" for m in out.pedagogy_moves
        ],
        verification=ver,
        latency_ms=out.latency_ms,
    )


@router.get("/subjects", response_model=SubjectsResponse)
@limiter.limit(_default_limit)
async def list_subjects(
    request: Request,
    response: Response,
    pipeline: TutorPipeline = Depends(get_tutor_pipeline),
) -> SubjectsResponse:
    """List configured subjects, lecturer personas, and live Qdrant index counts."""
    subject_infos: list[SubjectInfo] = []
    for sub in pipeline.registry.list_subjects():
        personas = [
            PersonaInfo(
                persona_id=p.persona_id,
                display_name=p.display_name,
                inspired_by_source=str(p.profile.get("inspired_by_source", "")),
                simulation_disclaimer=str(p.profile.get("simulation_disclaimer", "")),
                notation_preferences={
                    str(k): str(v) for k, v in p.profile.get("notation_preferences", {}).items()
                },
            )
            for p in sub.personas.values()
        ]
        subject_infos.append(
            SubjectInfo(
                subject_id=sub.subject_id,
                display_name=sub.display_name,
                display_name_vi=sub.display_name_vi,
                tier=sub.tier,
                evaluation_scope=sub.evaluation_scope,
                description=sub.description,
                knowledge_chunks_indexed=pipeline.store.collection_count(sub.knowledge_collection),
                persona_exemplars_indexed=pipeline.store.collection_count(sub.persona_collection),
                personas=personas,
            )
        )

    boot = getattr(request.app.state, "bootstrap_status", None)
    return SubjectsResponse(
        qdrant_ready=pipeline.store.is_ready,
        bootstrap_state=boot.state if boot is not None else "ready",
        pedagogy_moves_indexed=pipeline.store.collection_count(PEDAGOGY_COLLECTION),
        subjects=subject_infos,
    )


@router.post("/chat", response_model=TutorChatResponse)
@limiter.limit(_chat_limit)
async def tutor_chat(
    request: Request,
    response: Response,
    payload: TutorChatRequest,
    pipeline: TutorPipeline = Depends(get_tutor_pipeline),
) -> TutorChatResponse:
    """Run Persona-Aware Dual-Retrieval RAG (M1-M5) with Groundedness & Code Math Verification."""
    started = time.perf_counter()
    telemetry = getattr(request.app.state, "telemetry", None)
    try:
        out = await pipeline.answer(
            subject_id=payload.subject_id,
            persona_id=payload.persona_id,
            question=payload.question,
            pipeline_mode=payload.pipeline_mode,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            enable_thinking=payload.enable_thinking,
            run_verification=payload.run_verification,
        )
        if telemetry is not None:
            ver = out.verification
            telemetry.record(
                endpoint="/api/v1/tutor/chat",
                subject_id=out.subject_id,
                persona_id=out.persona_id,
                pipeline_mode=out.pipeline_mode,
                intent=out.query_analysis.intent,
                status="ok",
                total_ms=out.latency_ms.get("total", (time.perf_counter() - started) * 1000.0),
                query_analysis_ms=out.latency_ms.get("query_analysis", 0.0),
                retrieval_ms=out.latency_ms.get("retrieval", 0.0),
                generation_ms=out.latency_ms.get("generation", 0.0),
                verification_ms=out.latency_ms.get("verification", 0.0),
                prompt_tokens=out.usage.prompt_tokens if out.usage else 0,
                completion_tokens=out.usage.completion_tokens if out.usage else 0,
                groundedness_score=ver.groundedness_score if ver else None,
                citations_count=len(out.knowledge_chunks),
                citations_valid=ver.citations_valid if ver else None,
                math_verified=ver.math_verified if (ver and ver.math_verification_ran) else None,
            )
        return _to_chat_response(out)
    except KeyError as exc:
        if telemetry is not None:
            telemetry.record(
                endpoint="/api/v1/tutor/chat",
                subject_id=payload.subject_id,
                persona_id=payload.persona_id,
                pipeline_mode=payload.pipeline_mode,
                intent="unknown",
                status="error",
                total_ms=(time.perf_counter() - started) * 1000.0,
                error_detail=str(exc),
            )
        raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc
    except UpstreamAIError as exc:
        if telemetry is not None:
            telemetry.record(
                endpoint="/api/v1/tutor/chat",
                subject_id=payload.subject_id,
                persona_id=payload.persona_id,
                pipeline_mode=payload.pipeline_mode,
                intent="unknown",
                status="error",
                total_ms=(time.perf_counter() - started) * 1000.0,
                error_detail=exc.detail,
            )
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post("/chat/adaptive", response_model=TutorAdaptiveChatResponse)
@limiter.limit(_chat_limit)
async def tutor_chat_adaptive(
    request: Request,
    response: Response,
    payload: TutorChatRequest,
    pipeline: TutorPipeline = Depends(get_tutor_pipeline),
) -> TutorAdaptiveChatResponse:
    """Return 2 lecturer options when curriculum data matches, else 1 direct reply."""
    started = time.perf_counter()
    telemetry = getattr(request.app.state, "telemetry", None)
    try:
        analysis, shared_chunks, has_curriculum, outputs = await pipeline.answer_adaptive(
            subject_id=payload.subject_id,
            persona_id=payload.persona_id,
            question=payload.question,
            pipeline_mode=payload.pipeline_mode,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            enable_thinking=payload.enable_thinking,
            run_verification=payload.run_verification,
        )
        if telemetry is not None:
            total_ms = (time.perf_counter() - started) * 1000.0
            gen_ms = max((o.latency_ms.get("generation", 0.0) for o in outputs), default=0.0)
            prompt_tokens = sum(o.usage.prompt_tokens for o in outputs if o.usage)
            comp_tokens = sum(o.usage.completion_tokens for o in outputs if o.usage)
            telemetry.record(
                endpoint="/api/v1/tutor/chat/adaptive",
                subject_id=payload.subject_id,
                persona_id=" | ".join(o.persona_id for o in outputs),
                pipeline_mode=payload.pipeline_mode,
                intent=analysis.intent,
                status="ok",
                total_ms=total_ms,
                query_analysis_ms=outputs[0].latency_ms.get("query_analysis", 0.0),
                retrieval_ms=outputs[0].latency_ms.get("retrieval", 0.0),
                generation_ms=gen_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=comp_tokens,
                citations_count=len(shared_chunks),
            )
        return TutorAdaptiveChatResponse(
            subject_id=payload.subject_id,
            question=payload.question,
            pipeline_mode=payload.pipeline_mode,
            mode="dual" if (has_curriculum and len(outputs) >= 2) else "single",
            has_curriculum_data=has_curriculum,
            query_analysis=QueryAnalysisSchema(
                intent=analysis.intent,
                english_query=analysis.english_query,
                topic_hint=analysis.topic_hint,
                pedagogical_move=analysis.pedagogical_move,
                needs_math_verification=analysis.needs_math_verification,
            ),
            shared_citations=_to_citations(shared_chunks),
            options=[_to_chat_response(o) for o in outputs],
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc
    except UpstreamAIError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc


@router.post("/compare", response_model=TutorCompareResponse)
@limiter.limit(_chat_limit)
async def tutor_compare(
    request: Request,
    response: Response,
    payload: TutorCompareRequest,
    pipeline: TutorPipeline = Depends(get_tutor_pipeline),
) -> TutorCompareResponse:
    """Compare two lecturer personas side-by-side on the exact same retrieved Knowledge Context."""
    started = time.perf_counter()
    telemetry = getattr(request.app.state, "telemetry", None)
    try:
        subject = pipeline.registry.get_subject(payload.subject_id)
        persona_ids = payload.persona_ids or list(subject.personas.keys())[:2]
        if len(persona_ids) < 2:
            raise HTTPException(
                status_code=400,
                detail=f"Subject '{payload.subject_id}' must have at least 2 personas to compare.",
            )
        analysis, shared_chunks, outputs = await pipeline.compare_personas(
            subject_id=payload.subject_id,
            persona_ids=persona_ids,
            question=payload.question,
            pipeline_mode=payload.pipeline_mode,
            temperature=payload.temperature,
            max_tokens=payload.max_tokens,
            run_verification=payload.run_verification,
        )
        if telemetry is not None:
            total_ms = (time.perf_counter() - started) * 1000.0
            gen_ms = sum(o.latency_ms.get("generation", 0.0) for o in outputs)
            comp_tokens = sum(o.usage.completion_tokens for o in outputs if o.usage)
            prompt_tokens = sum(o.usage.prompt_tokens for o in outputs if o.usage)
            telemetry.record(
                endpoint="/api/v1/tutor/compare",
                subject_id=payload.subject_id,
                persona_id=" vs ".join(persona_ids),
                pipeline_mode=payload.pipeline_mode,
                intent=analysis.intent,
                status="ok",
                total_ms=total_ms,
                query_analysis_ms=outputs[0].latency_ms.get("query_analysis", 0.0)
                if outputs
                else 0.0,
                retrieval_ms=outputs[0].latency_ms.get("retrieval", 0.0) if outputs else 0.0,
                generation_ms=gen_ms,
                prompt_tokens=prompt_tokens,
                completion_tokens=comp_tokens,
                citations_count=len(shared_chunks),
            )
        return TutorCompareResponse(
            subject_id=payload.subject_id,
            question=payload.question,
            pipeline_mode=payload.pipeline_mode,
            query_analysis=QueryAnalysisSchema(
                intent=analysis.intent,
                english_query=analysis.english_query,
                topic_hint=analysis.topic_hint,
                pedagogical_move=analysis.pedagogical_move,
                needs_math_verification=analysis.needs_math_verification,
            ),
            shared_citations=_to_citations(shared_chunks),
            results=[_to_chat_response(o) for o in outputs],
        )
    except KeyError as exc:
        if telemetry is not None:
            telemetry.record(
                endpoint="/api/v1/tutor/compare",
                subject_id=payload.subject_id,
                persona_id="compare",
                pipeline_mode=payload.pipeline_mode,
                intent="unknown",
                status="error",
                total_ms=(time.perf_counter() - started) * 1000.0,
                error_detail=str(exc),
            )
        raise HTTPException(status_code=404, detail=str(exc).strip("'\"")) from exc
    except UpstreamAIError as exc:
        if telemetry is not None:
            telemetry.record(
                endpoint="/api/v1/tutor/compare",
                subject_id=payload.subject_id,
                persona_id="compare",
                pipeline_mode=payload.pipeline_mode,
                intent="unknown",
                status="error",
                total_ms=(time.perf_counter() - started) * 1000.0,
                error_detail=exc.detail,
            )
        raise HTTPException(status_code=exc.status_code, detail=exc.detail) from exc
