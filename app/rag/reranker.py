"""Separate rerankers for Knowledge Retrieval and Persona Exemplar Retrieval.

Knowledge chunks (factual grounding) and Persona exemplars (style/method demonstrations)
are ALWAYS ranked independently so scores stay interpretable and never crowd each other out.
"""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from app.rag.query_analyzer import QueryAnalysis
from app.rag.vector_store import RetrievedChunk, tokenize_bm25
from app.schemas import ChatMessage, ChatRequest
from app.services.llm_client import AIService

logger = logging.getLogger("edututor.reranker")

_INTENT_EXEMPLAR_MAP: dict[str, set[str]] = {
    "concept": {"concept", "intuition", "worked_example"},
    "formula": {"formula", "derivation", "worked_example"},
    "calculation": {"worked_example", "derivation", "formula", "code_walkthrough"},
    "derivation": {"derivation", "formula", "intuition"},
    "hint": {"intuition", "worked_example", "concept"},
    "check_error": {"worked_example", "intuition", "derivation"},
}


def rrf_fuse_knowledge(
    dense_results: list[RetrievedChunk],
    bm25_results: list[RetrievedChunk],
    rrf_k: int = 60,
    dense_weight: float = 0.65,
    bm25_weight: float = 0.35,
) -> list[RetrievedChunk]:
    """Reciprocal Rank Fusion combining cross-lingual Dense and English-query BM25 results."""
    fused_scores: dict[str, float] = {}
    items: dict[str, RetrievedChunk] = {}

    for rank, item in enumerate(dense_results, start=1):
        fused_scores[item.item_id] = fused_scores.get(item.item_id, 0.0) + dense_weight / (
            rrf_k + rank
        )
        meta = dict(item.metadata)
        meta["dense_score"] = round(item.score, 4)
        meta["dense_rank"] = rank
        items[item.item_id] = RetrievedChunk(
            item_id=item.item_id,
            content=item.content,
            score=item.score,
            channel="hybrid",
            metadata=meta,
        )

    for rank, item in enumerate(bm25_results, start=1):
        fused_scores[item.item_id] = fused_scores.get(item.item_id, 0.0) + bm25_weight / (
            rrf_k + rank
        )
        if item.item_id in items:
            items[item.item_id].metadata["bm25_score"] = round(item.score, 4)
            items[item.item_id].metadata["bm25_rank"] = rank
        else:
            meta = dict(item.metadata)
            meta["bm25_score"] = round(item.score, 4)
            meta["bm25_rank"] = rank
            items[item.item_id] = RetrievedChunk(
                item_id=item.item_id,
                content=item.content,
                score=0.0,
                channel="hybrid",
                metadata=meta,
            )

    ranked = sorted(fused_scores.items(), key=lambda kv: kv[1], reverse=True)
    output: list[RetrievedChunk] = []
    for item_id, score in ranked:
        chunk = items[item_id]
        chunk.score = round(score, 6)
        output.append(chunk)
    return output


def _hybrid_rerank_knowledge_sync(
    candidates: list[RetrievedChunk],
    analysis: QueryAnalysis,
    top_k: int,
) -> list[RetrievedChunk]:
    """Fast zero-extra-RAM reranker blending RRF, cosine score, lexical overlap, and intent."""
    if not candidates:
        return []

    q_tokens = set(tokenize_bm25(analysis.english_query))
    max_rrf = max(c.score for c in candidates) or 1.0

    scored: list[tuple[float, RetrievedChunk]] = []
    for cand in candidates:
        norm_rrf = cand.score / max_rrf
        dense_sc = float(cand.metadata.get("dense_score", 0.0))

        heading_text = f"{cand.metadata.get('chapter', '')} {cand.metadata.get('section', '')}"
        heading_tokens = set(tokenize_bm25(heading_text))
        body_tokens = set(tokenize_bm25(cand.content[:800]))

        q_denom = max(1, len(q_tokens))
        heading_overlap = len(q_tokens & heading_tokens) / q_denom
        body_overlap = len(q_tokens & body_tokens) / q_denom

        intent_bonus = 0.0
        if analysis.intent in {"formula", "calculation", "derivation"} and cand.metadata.get(
            "has_formula"
        ):
            intent_bonus += 0.08
        if analysis.topic_hint and analysis.topic_hint in " ".join(
            cand.metadata.get("topic_tags", [])
        ):
            intent_bonus += 0.08
        if cand.metadata.get("content_type") == "exercise":
            intent_bonus -= 0.06

        final_score = (
            0.45 * norm_rrf
            + 0.30 * dense_sc
            + 0.15 * body_overlap
            + 0.10 * heading_overlap
            + intent_bonus
        )
        meta = dict(cand.metadata)
        meta["rerank_score"] = round(final_score, 4)
        scored.append(
            (
                final_score,
                RetrievedChunk(
                    item_id=cand.item_id,
                    content=cand.content,
                    score=round(final_score, 4),
                    channel="hybrid_reranked",
                    metadata=meta,
                ),
            )
        )

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:top_k]]


async def _llm_listwise_rerank(
    candidates: list[RetrievedChunk],
    query: str,
    ai_service: AIService,
    top_k: int,
) -> list[RetrievedChunk] | None:
    """Optional listwise cross-scoring using the loaded LLM (0 extra VRAM)."""
    if len(candidates) <= 1:
        return candidates[:top_k]

    snippet_lines = []
    for idx, c in enumerate(candidates[:12], start=1):
        title = f"{c.metadata.get('chapter', '')} > {c.metadata.get('section', '')}"
        snippet = " ".join(c.content[:320].split())
        snippet_lines.append(f"[{idx}] ({title}): {snippet}")

    prompt = (
        "Score each passage from 0 to 10 for how directly it answers the student's question. "
        'Return ONLY valid JSON: {"scores": {"1": 8, "2": 3, ...}}.\n\n'
        f"Question: {query}\n\nPassages:\n" + "\n".join(snippet_lines)
    )
    try:
        resp = await ai_service.chat(
            ChatRequest(
                messages=[ChatMessage(role="user", content=prompt)],
                temperature=0.0,
                max_tokens=200,
                enable_thinking=False,
            )
        )
        raw = resp.reply.strip()
        m = re.search(r"\{[\s\S]*\}", raw)
        if not m:
            return None
        parsed = json.loads(m.group(0))
        score_map = parsed.get("scores", parsed)
        if not isinstance(score_map, dict):
            return None

        rescored: list[tuple[float, RetrievedChunk]] = []
        for idx, cand in enumerate(candidates[:12], start=1):
            llm_sc = float(score_map.get(str(idx), 0.0)) / 10.0
            blended = 0.65 * llm_sc + 0.35 * cand.score
            meta = dict(cand.metadata)
            meta["llm_rerank_score"] = round(llm_sc, 4)
            rescored.append(
                (
                    blended,
                    RetrievedChunk(
                        item_id=cand.item_id,
                        content=cand.content,
                        score=round(blended, 4),
                        channel="llm_reranked",
                        metadata=meta,
                    ),
                )
            )
        rescored.sort(key=lambda pair: pair[0], reverse=True)
        return [item for _, item in rescored[:top_k]]
    except Exception as exc:
        logger.warning("LLM reranker failed; falling back to hybrid reranker: %s", exc)
        return None


async def rerank_knowledge(
    candidates: list[RetrievedChunk],
    analysis: QueryAnalysis,
    top_k: int,
    backend: str = "hybrid",
    ai_service: AIService | None = None,
) -> list[RetrievedChunk]:
    """Dedicated Knowledge-branch reranker."""
    hybrid_top = _hybrid_rerank_knowledge_sync(candidates, analysis, top_k=max(top_k, 10))
    if backend == "llm" and ai_service is not None and len(hybrid_top) > top_k:
        llm_top = await _llm_listwise_rerank(
            hybrid_top, analysis.english_query, ai_service, top_k=top_k
        )
        if llm_top:
            return llm_top
    return hybrid_top[:top_k]


def rerank_persona_exemplars(
    candidates: list[RetrievedChunk],
    analysis: QueryAnalysis,
    persona_profile: dict[str, Any],
    top_k: int = 3,
) -> list[RetrievedChunk]:
    """Dedicated Persona-branch reranker (strictly separate from Knowledge reranking)."""
    if not candidates:
        return []

    target_intents = _INTENT_EXEMPLAR_MAP.get(analysis.intent, {"concept", "worked_example"})
    q_tokens = set(tokenize_bm25(analysis.english_query))
    notation_vals = persona_profile.get("notation_preferences", {}).values()
    notation_text = " ".join(str(v) for v in notation_vals)
    notation_tokens = set(tokenize_bm25(notation_text))

    scored: list[tuple[float, RetrievedChunk]] = []
    for cand in candidates:
        dense_sc = float(cand.score)
        ex_intent = str(cand.metadata.get("intent", ""))
        intent_match = 0.15 if ex_intent in target_intents else 0.0

        style_norm = min(1.0, float(cand.metadata.get("style_score", 4.0)) / 10.0)
        body_tokens = set(tokenize_bm25(cand.content[:600]))
        topic_overlap = len(q_tokens & body_tokens) / max(1, len(q_tokens))
        notation_overlap = 0.05 if (notation_tokens & body_tokens) else 0.0

        final_score = (
            0.55 * dense_sc
            + 0.20 * topic_overlap
            + 0.10 * style_norm
            + intent_match
            + notation_overlap
        )
        meta = dict(cand.metadata)
        meta["persona_rerank_score"] = round(final_score, 4)
        scored.append(
            (
                final_score,
                RetrievedChunk(
                    item_id=cand.item_id,
                    content=cand.content,
                    score=round(final_score, 4),
                    channel="persona_reranked",
                    metadata=meta,
                ),
            )
        )

    scored.sort(key=lambda pair: pair[0], reverse=True)
    return [item for _, item in scored[:top_k]]
