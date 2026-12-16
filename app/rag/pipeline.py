"""End-to-end Dual-Retrieval Persona-Aware RAG Pipeline (supports Ablation Modes M1-M5)."""

from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any, Literal

from app.config import Settings
from app.rag.prompt_builder import build_dynamic_prompt
from app.rag.query_analyzer import QueryAnalysis, analyze_query, heuristic_analyze
from app.rag.registry import SubjectConfig, SubjectRegistry
from app.rag.reranker import rerank_knowledge, rerank_persona_exemplars, rrf_fuse_knowledge
from app.rag.vector_store import DualVectorStore, RetrievedChunk
from app.rag.verifier import VerificationResult, generate_and_run_math_check, verify_answer
from app.schemas import ChatMessage, ChatRequest, EmbedRequest, TokenUsage
from app.services.llm_client import AIService, UpstreamAIError

logger = logging.getLogger("edututor.pipeline")

PipelineMode = Literal["M1", "M2", "M3", "M4", "M5"]

_MIN_BM25_CURRICULUM_SCORE = 2.5
_MIN_DENSE_CURRICULUM_SCORE = 0.50


def has_relevant_curriculum_data(
    analysis: QueryAnalysis,
    knowledge_chunks: list[RetrievedChunk],
) -> bool:
    """Return True only when the query is in scope and backed by strong retrieved docs."""
    if not analysis.in_subject_scope or not knowledge_chunks:
        return False
    max_bm25 = max(
        float(c.metadata.get("bm25_score", c.score if c.channel == "bm25" else 0.0))
        for c in knowledge_chunks
    )
    max_dense = max(
        float(c.metadata.get("dense_score", c.score if c.channel == "dense" else 0.0))
        for c in knowledge_chunks
    )
    return max_bm25 >= _MIN_BM25_CURRICULUM_SCORE or max_dense >= _MIN_DENSE_CURRICULUM_SCORE


@dataclass(frozen=True)
class ModeFlags:
    use_rag: bool
    use_hybrid_bm25: bool
    use_reranker: bool
    use_persona_profile: bool
    use_persona_retrieval: bool
    use_pedagogy: bool
    use_verification: bool


MODE_CONFIGS: dict[PipelineMode, ModeFlags] = {
    "M1": ModeFlags(
        use_rag=False,
        use_hybrid_bm25=False,
        use_reranker=False,
        use_persona_profile=False,
        use_persona_retrieval=False,
        use_pedagogy=False,
        use_verification=False,
    ),
    "M2": ModeFlags(
        use_rag=True,
        use_hybrid_bm25=False,
        use_reranker=False,
        use_persona_profile=False,
        use_persona_retrieval=False,
        use_pedagogy=False,
        use_verification=False,
    ),
    "M3": ModeFlags(
        use_rag=True,
        use_hybrid_bm25=True,
        use_reranker=True,
        use_persona_profile=True,
        use_persona_retrieval=False,
        use_pedagogy=False,
        use_verification=False,
    ),
    "M4": ModeFlags(
        use_rag=True,
        use_hybrid_bm25=True,
        use_reranker=True,
        use_persona_profile=True,
        use_persona_retrieval=True,
        use_pedagogy=False,
        use_verification=False,
    ),
    "M5": ModeFlags(
        use_rag=True,
        use_hybrid_bm25=True,
        use_reranker=True,
        use_persona_profile=True,
        use_persona_retrieval=True,
        use_pedagogy=True,
        use_verification=True,
    ),
}


@dataclass
class TutorRunOutput:
    subject_id: str
    persona_id: str
    persona_display_name: str
    simulation_disclaimer: str
    pipeline_mode: PipelineMode
    answer: str
    reasoning: str | None
    model: str
    query_analysis: QueryAnalysis
    knowledge_chunks: list[RetrievedChunk]
    persona_exemplars: list[RetrievedChunk]
    pedagogy_moves: list[RetrievedChunk]
    verification: VerificationResult | None
    latency_ms: dict[str, float]
    usage: TokenUsage | None = None


class TutorPipeline:
    """Orchestrates Query Analysis -> Dual Retrieval -> Dynamic Prompt -> LLM -> Verification."""

    def __init__(
        self,
        settings: Settings,
        registry: SubjectRegistry,
        vector_store: DualVectorStore,
        ai_service: AIService,
    ) -> None:
        self._settings = settings
        self.registry = registry
        self.store = vector_store
        self._ai = ai_service

    async def _embed_query(self, text: str) -> list[float] | None:
        try:
            resp = await self._ai.embed(EmbedRequest(texts=[text]))
            return resp.embeddings[0]
        except UpstreamAIError as exc:
            logger.warning(
                "Query embedding unavailable (%s); degrading gracefully to BM25 retrieval.",
                exc.detail,
            )
            return None

    async def _retrieve_knowledge(
        self,
        subject: SubjectConfig,
        analysis: QueryAnalysis,
        query_vector: list[float] | None,
        flags: ModeFlags,
    ) -> list[RetrievedChunk]:
        if not flags.use_rag:
            return []

        top_k = self._settings.rag_top_k_knowledge
        n_cand = self._settings.rag_rerank_candidates
        dense_hits = (
            self.store.search_knowledge_dense(
                subject.knowledge_collection,
                query_vector=query_vector,
                top_k=n_cand if flags.use_reranker else top_k,
            )
            if query_vector
            else []
        )
        if not flags.use_hybrid_bm25 and dense_hits:
            return dense_hits[:top_k]

        bm25_hits = self.store.search_knowledge_bm25(
            subject.subject_id,
            query_text=analysis.english_query,
            top_k=n_cand,
        )
        fused = rrf_fuse_knowledge(dense_hits, bm25_hits) if dense_hits else bm25_hits
        if not flags.use_reranker:
            return fused[:top_k]

        return await rerank_knowledge(
            candidates=fused[:n_cand],
            analysis=analysis,
            top_k=top_k,
            backend=self._settings.reranker_backend,
            ai_service=self._ai,
        )

    def _retrieve_persona_and_pedagogy(
        self,
        subject: SubjectConfig,
        persona_id: str,
        persona_profile: dict[str, Any],
        analysis: QueryAnalysis,
        query_vector: list[float] | None,
        flags: ModeFlags,
    ) -> tuple[list[RetrievedChunk], list[RetrievedChunk]]:
        persona_exemplars: list[RetrievedChunk] = []
        if flags.use_persona_retrieval:
            try:
                raw_exemplars = self.store.search_persona_exemplars(
                    collection_name=subject.persona_collection,
                    query_vector=query_vector,
                    persona_id=persona_id,
                    top_k=max(8, self._settings.rag_top_k_persona * 3),
                    query_text=analysis.english_query,
                )
            except TypeError:
                raw_exemplars = self.store.search_persona_exemplars(
                    collection_name=subject.persona_collection,
                    query_vector=query_vector or [],
                    persona_id=persona_id,
                    top_k=max(8, self._settings.rag_top_k_persona * 3),
                )
            persona_exemplars = rerank_persona_exemplars(
                candidates=raw_exemplars,
                analysis=analysis,
                persona_profile=persona_profile,
                top_k=self._settings.rag_top_k_persona,
            )

        pedagogy_moves: list[RetrievedChunk] = []
        if flags.use_pedagogy and analysis.intent in {"hint", "check_error"}:
            target_moves = (
                ["focus", "probing"] if analysis.intent == "hint" else ["probing", "focus"]
            )
            try:
                pedagogy_moves = self.store.search_pedagogy_moves(
                    query_vector=query_vector,
                    move_types=target_moves,
                    top_k=self._settings.rag_top_k_pedagogy,
                    query_text=analysis.english_query,
                )
            except TypeError:
                pedagogy_moves = self.store.search_pedagogy_moves(
                    query_vector=query_vector or [],
                    move_types=target_moves,
                    top_k=self._settings.rag_top_k_pedagogy,
                )

        return persona_exemplars, pedagogy_moves

    async def _generate_and_verify(
        self,
        *,
        subject: SubjectConfig,
        persona_id: str,
        persona_display_name: str,
        persona_profile: dict[str, Any],
        analysis: QueryAnalysis,
        knowledge_chunks: list[RetrievedChunk],
        persona_exemplars: list[RetrievedChunk],
        pedagogy_moves: list[RetrievedChunk],
        pipeline_mode: PipelineMode,
        flags: ModeFlags,
        temperature: float,
        max_tokens: int,
        enable_thinking: bool,
        run_verification: bool,
        qa_ms: float,
        ret_ms: float,
        run_groundedness_llm: bool = True,
        precomputed_math: tuple[str | None, bool, str | None] | None = None,
    ) -> TutorRunOutput:
        system_prompt, user_prompt = build_dynamic_prompt(
            subject_name=subject.display_name,
            analysis=analysis,
            persona_profile=persona_profile if flags.use_persona_profile else None,
            knowledge_chunks=knowledge_chunks,
            persona_exemplars=persona_exemplars,
            pedagogy_moves=pedagogy_moves,
            use_rag=flags.use_rag,
            use_persona_profile=flags.use_persona_profile,
            use_persona_retrieval=flags.use_persona_retrieval,
            use_pedagogy=flags.use_pedagogy,
        )

        t_gen = time.perf_counter()
        chat_resp = await self._ai.chat(
            ChatRequest(
                system_prompt=system_prompt,
                messages=[ChatMessage(role="user", content=user_prompt)],
                temperature=temperature,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
            )
        )
        gen_ms = round((time.perf_counter() - t_gen) * 1000.0, 2)

        verification: VerificationResult | None = None
        ver_ms = 0.0
        final_answer = chat_resp.reply
        if (
            flags.use_verification
            and run_verification
            and self._settings.rag_enable_verification
            and analysis.in_subject_scope
        ):
            t_ver = time.perf_counter()
            verification = await verify_answer(
                analysis=analysis,
                answer=final_answer,
                knowledge_chunks=knowledge_chunks,
                ai_service=self._ai,
                math_timeout_seconds=self._settings.rag_math_timeout_seconds,
                run_groundedness_llm=run_groundedness_llm,
                precomputed_math=precomputed_math,
            )
            ver_ms = round((time.perf_counter() - t_ver) * 1000.0, 2)
            if verification.math_verification_ran and verification.math_verified is False:
                if verification.math_output and not verification.math_output.startswith("Blocked"):
                    final_answer += (
                        f"\n\n> **[Kiểm chứng tính toán tự động (Python/NumPy)]:** "
                        f"`{verification.math_output}`"
                    )

        total_ms = round(qa_ms + ret_ms + gen_ms + ver_ms, 2)
        return TutorRunOutput(
            subject_id=subject.subject_id,
            persona_id=persona_id,
            persona_display_name=persona_display_name,
            simulation_disclaimer=str(
                persona_profile.get(
                    "simulation_disclaimer",
                    "AI tutor simulation based on public academic materials.",
                )
            ),
            pipeline_mode=pipeline_mode,
            answer=final_answer,
            reasoning=chat_resp.reasoning,
            model=chat_resp.model,
            query_analysis=analysis,
            knowledge_chunks=knowledge_chunks,
            persona_exemplars=persona_exemplars,
            pedagogy_moves=pedagogy_moves,
            verification=verification,
            latency_ms={
                "query_analysis": qa_ms,
                "retrieval": ret_ms,
                "generation": gen_ms,
                "verification": ver_ms,
                "total": total_ms,
            },
            usage=chat_resp.usage,
        )

    async def answer(
        self,
        *,
        subject_id: str,
        persona_id: str,
        question: str,
        pipeline_mode: PipelineMode = "M5",
        temperature: float = 0.3,
        max_tokens: int = 2048,
        enable_thinking: bool = False,
        run_verification: bool = True,
    ) -> TutorRunOutput:
        subject = self.registry.get_subject(subject_id)
        persona = self.registry.get_persona(subject_id, persona_id)
        flags = MODE_CONFIGS[pipeline_mode]

        t_qa = time.perf_counter()
        if flags.use_hybrid_bm25 or flags.use_pedagogy or flags.use_verification:
            analysis = await analyze_query(question, subject.display_name, self._ai, use_llm=True)
        else:
            analysis = heuristic_analyze(question)
        qa_ms = round((time.perf_counter() - t_qa) * 1000.0, 2)

        t_ret = time.perf_counter()
        knowledge_chunks: list[RetrievedChunk] = []
        persona_exemplars: list[RetrievedChunk] = []
        pedagogy_moves: list[RetrievedChunk] = []
        if analysis.in_subject_scope and (
            flags.use_rag or flags.use_persona_retrieval or flags.use_pedagogy
        ):
            # Embed original + English rewrite so BGE-M3 captures both Vietnamese and English terms
            embed_input = (
                f"{analysis.original_query}\n{analysis.english_query}"
                if analysis.english_query != analysis.original_query
                else analysis.original_query
            )
            q_vec = await self._embed_query(embed_input)
            knowledge_chunks = await self._retrieve_knowledge(subject, analysis, q_vec, flags)
            persona_exemplars, pedagogy_moves = self._retrieve_persona_and_pedagogy(
                subject, persona.persona_id, persona.profile, analysis, q_vec, flags
            )
        ret_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

        return await self._generate_and_verify(
            subject=subject,
            persona_id=persona.persona_id,
            persona_display_name=persona.display_name,
            persona_profile=persona.profile,
            analysis=analysis,
            knowledge_chunks=knowledge_chunks,
            persona_exemplars=persona_exemplars,
            pedagogy_moves=pedagogy_moves,
            pipeline_mode=pipeline_mode,
            flags=flags,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            run_verification=run_verification,
            qa_ms=qa_ms,
            ret_ms=ret_ms,
        )

    async def compare_personas(
        self,
        *,
        subject_id: str,
        persona_ids: list[str],
        question: str,
        pipeline_mode: PipelineMode = "M5",
        temperature: float = 0.3,
        max_tokens: int = 1600,
        run_verification: bool = True,
    ) -> tuple[QueryAnalysis, list[RetrievedChunk], list[TutorRunOutput]]:
        """Controlled comparison: identical Knowledge Context, varying ONLY Persona."""
        subject = self.registry.get_subject(subject_id)
        personas = [self.registry.get_persona(subject_id, pid) for pid in persona_ids]
        flags = MODE_CONFIGS[pipeline_mode]

        t_qa = time.perf_counter()
        analysis = await analyze_query(question, subject.display_name, self._ai, use_llm=True)
        qa_ms = round((time.perf_counter() - t_qa) * 1000.0, 2)

        t_ret = time.perf_counter()
        embed_input = (
            f"{analysis.original_query}\n{analysis.english_query}"
            if analysis.english_query != analysis.original_query
            else analysis.original_query
        )
        q_vec = await self._embed_query(embed_input)
        shared_knowledge = await self._retrieve_knowledge(subject, analysis, q_vec, flags)
        shared_ret_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

        outputs: list[TutorRunOutput] = []
        for persona in personas:
            t_p = time.perf_counter()
            exemplars, ped_moves = self._retrieve_persona_and_pedagogy(
                subject, persona.persona_id, persona.profile, analysis, q_vec, flags
            )
            p_ret_ms = round(shared_ret_ms + (time.perf_counter() - t_p) * 1000.0, 2)
            out = await self._generate_and_verify(
                subject=subject,
                persona_id=persona.persona_id,
                persona_display_name=persona.display_name,
                persona_profile=persona.profile,
                analysis=analysis,
                knowledge_chunks=shared_knowledge,
                persona_exemplars=exemplars,
                pedagogy_moves=ped_moves,
                pipeline_mode=pipeline_mode,
                flags=flags,
                temperature=temperature,
                max_tokens=max_tokens,
                enable_thinking=False,
                run_verification=run_verification,
                qa_ms=qa_ms,
                ret_ms=p_ret_ms,
            )
            outputs.append(out)

        return analysis, shared_knowledge, outputs

    async def answer_adaptive(
        self,
        *,
        subject_id: str,
        persona_id: str,
        question: str,
        pipeline_mode: PipelineMode = "M5",
        temperature: float = 0.25,
        max_tokens: int = 2048,
        enable_thinking: bool = False,
        run_verification: bool = True,
    ) -> tuple[QueryAnalysis, list[RetrievedChunk], bool, list[TutorRunOutput]]:
        """Adaptive chat: return 2 lecturer options when curriculum data matches, else 1 reply."""
        subject = self.registry.get_subject(subject_id)
        primary_persona = self.registry.get_persona(subject_id, persona_id)
        flags = MODE_CONFIGS[pipeline_mode]

        t_qa = time.perf_counter()
        if flags.use_hybrid_bm25 or flags.use_pedagogy or flags.use_verification:
            analysis = await analyze_query(question, subject.display_name, self._ai, use_llm=True)
        else:
            analysis = heuristic_analyze(question)
        qa_ms = round((time.perf_counter() - t_qa) * 1000.0, 2)

        t_ret = time.perf_counter()
        q_vec: list[float] | None = None
        shared_knowledge: list[RetrievedChunk] = []
        if analysis.in_subject_scope and flags.use_rag:
            embed_input = (
                f"{analysis.original_query}\n{analysis.english_query}"
                if analysis.english_query != analysis.original_query
                else analysis.original_query
            )
            q_vec = await self._embed_query(embed_input)
            shared_knowledge = await self._retrieve_knowledge(subject, analysis, q_vec, flags)
        shared_ret_ms = round((time.perf_counter() - t_ret) * 1000.0, 2)

        has_curriculum = has_relevant_curriculum_data(analysis, shared_knowledge)
        all_personas = list(subject.personas.values())
        ordered_personas = [primary_persona] + [
            p for p in all_personas if p.persona_id != primary_persona.persona_id
        ]

        # When no matching curriculum material exists, generate only 1 clean answer (no choice UI)
        if not has_curriculum or len(ordered_personas) < 2:
            if not analysis.in_subject_scope:
                shared_knowledge = []
                exemplars, ped_moves = [], []
            else:
                exemplars, ped_moves = self._retrieve_persona_and_pedagogy(
                    subject,
                    primary_persona.persona_id,
                    primary_persona.profile,
                    analysis,
                    q_vec,
                    flags,
                )
            single = await self._generate_and_verify(
                subject=subject,
                persona_id=primary_persona.persona_id,
                persona_display_name=primary_persona.display_name,
                persona_profile=primary_persona.profile,
                analysis=analysis,
                knowledge_chunks=shared_knowledge,
                persona_exemplars=exemplars,
                pedagogy_moves=ped_moves,
                pipeline_mode=pipeline_mode,
                flags=flags,
                temperature=temperature,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                run_verification=run_verification and has_curriculum,
                qa_ms=qa_ms,
                ret_ms=shared_ret_ms,
                run_groundedness_llm=False,
            )
            return analysis, shared_knowledge, False, [single]

        # Curriculum matched: prepare both lecturer options sharing the exact same textbook chunks
        selected_personas = ordered_personas[:2]
        persona_contexts = [
            (
                p,
                *self._retrieve_persona_and_pedagogy(
                    subject, p.persona_id, p.profile, analysis, q_vec, flags
                ),
            )
            for p in selected_personas
        ]

        need_shared_math = (
            flags.use_verification
            and run_verification
            and self._settings.rag_enable_verification
            and analysis.needs_math_verification
        )
        math_task = (
            generate_and_run_math_check(
                query=analysis.original_query,
                ai_service=self._ai,
                math_timeout_seconds=self._settings.rag_math_timeout_seconds,
            )
            if need_shared_math
            else None
        )

        # Generate both lecturer answers concurrently; compute Python math check once if needed
        async def _run_persona(
            p: Any,
            ex: list[RetrievedChunk],
            ped: list[RetrievedChunk],
            pre_math: tuple[str | None, bool, str | None] | None,
        ) -> TutorRunOutput:
            return await self._generate_and_verify(
                subject=subject,
                persona_id=p.persona_id,
                persona_display_name=p.display_name,
                persona_profile=p.profile,
                analysis=analysis,
                knowledge_chunks=shared_knowledge,
                persona_exemplars=ex,
                pedagogy_moves=ped,
                pipeline_mode=pipeline_mode,
                flags=flags,
                temperature=temperature,
                max_tokens=max_tokens,
                enable_thinking=enable_thinking,
                run_verification=run_verification,
                qa_ms=qa_ms,
                ret_ms=shared_ret_ms,
                run_groundedness_llm=False,
                precomputed_math=pre_math,
            )

        precomputed_math: tuple[str | None, bool, str | None] | None = None
        if math_task is not None:
            precomputed_math = await math_task

        raw_results = await asyncio.gather(
            *(_run_persona(p, ex, ped, precomputed_math) for p, ex, ped in persona_contexts),
            return_exceptions=True,
        )

        outputs: list[TutorRunOutput] = []
        first_err: Exception | None = None
        for res in raw_results:
            if isinstance(res, Exception):
                if first_err is None:
                    first_err = res
                logger.warning("One dual-response option failed; degrading cleanly: %s", res)
            else:
                outputs.append(res)

        if not outputs:
            assert first_err is not None
            raise first_err

        return analysis, shared_knowledge, len(outputs) >= 2, outputs
