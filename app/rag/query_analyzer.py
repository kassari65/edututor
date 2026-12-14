"""Query Analysis: Intent classification + Cross-lingual Vietnamese->English query rewrite."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from typing import Literal

from app.schemas import ChatMessage, ChatRequest
from app.services.llm_client import AIService

logger = logging.getLogger("edututor.query_analyzer")

IntentType = Literal["concept", "formula", "calculation", "derivation", "hint", "check_error"]
PedagogyMove = Literal["focus", "probing", "telling"]

_VALID_INTENTS: set[str] = {
    "concept",
    "formula",
    "calculation",
    "derivation",
    "hint",
    "check_error",
}

_HINT_PATTERNS = re.compile(
    r"(gợi ý|đừng giải hết|chưa biết bước|hướng dẫn từng bước|hint|guide me|don't give.*answer)",
    re.IGNORECASE,
)
_ERROR_PATTERNS = re.compile(
    r"(em sai ở đâu|sai không|đúng hay sai|có hợp lý không|em làm như sau|"
    r"kiểm tra bài|check my|why.*wrong|lỗi ở đâu)",
    re.IGNORECASE,
)
_CALC_PATTERNS = re.compile(
    r"(tính\s|tính toán|bằng bao nhiêu|compute|calculate|evaluate|sau \d+ bước|"
    r"kích thước đầu ra|tổng số tham số|làm tròn|\[\s*-?\d)",
    re.IGNORECASE,
)
_DERIVE_PATTERNS = re.compile(
    r"(chứng minh|suy diễn|thiết lập bài toán|derive|proof|show that)",
    re.IGNORECASE,
)
_FORMULA_PATTERNS = re.compile(
    r"(công thức|quy tắc cập nhật|viết công thức|ký hiệu|formula|equation|update rule)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class QueryAnalysis:
    original_query: str
    intent: IntentType
    english_query: str
    topic_hint: str
    pedagogical_move: PedagogyMove
    needs_math_verification: bool
    is_vietnamese: bool


def _detect_vietnamese(text: str) -> bool:
    return bool(
        re.search(
            r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
            text.lower(),
        )
    )


def _rule_based_intent(query: str) -> tuple[IntentType, bool]:
    if _HINT_PATTERNS.search(query):
        return "hint", False
    if _ERROR_PATTERNS.search(query):
        return "check_error", False
    if _CALC_PATTERNS.search(query):
        return "calculation", True
    if _DERIVE_PATTERNS.search(query):
        return "derivation", False
    if _FORMULA_PATTERNS.search(query):
        return "formula", False
    return "concept", False


def _intent_to_pedagogy_move(intent: IntentType) -> PedagogyMove:
    if intent == "hint":
        return "focus"
    if intent == "check_error":
        return "probing"
    return "telling"


def _extract_json_object(raw: str) -> dict | None:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL).strip()
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    try:
        parsed = json.loads(text[start : end + 1])
        return parsed if isinstance(parsed, dict) else None
    except json.JSONDecodeError:
        return None


def heuristic_analyze(query: str) -> QueryAnalysis:
    """Zero-latency deterministic fallback when LLM query analysis is skipped or fails."""
    intent, needs_math = _rule_based_intent(query)
    return QueryAnalysis(
        original_query=query,
        intent=intent,
        english_query=query,
        topic_hint="",
        pedagogical_move=_intent_to_pedagogy_move(intent),
        needs_math_verification=needs_math,
        is_vietnamese=_detect_vietnamese(query),
    )


async def analyze_query(
    query: str,
    subject_name: str,
    ai_service: AIService,
    use_llm: bool = True,
) -> QueryAnalysis:
    """Classify student intent and produce a concise English query for cross-lingual BM25."""
    fallback = heuristic_analyze(query)
    if not use_llm:
        return fallback

    system_prompt = (
        "You are a fast query analyzer for a university AI tutoring RAG system. "
        "Return ONLY valid JSON with no markdown or extra commentary:\n"
        '{"intent": "concept|formula|calculation|derivation|hint|check_error", '
        '"english_query": "concise technical English search query for BM25", '
        '"topic_hint": "short snake_case topic tag", '
        '"needs_math_verification": true_or_false}\n'
        "Rules:\n"
        "- Use intent='hint' if the student asks for a hint without revealing the full answer.\n"
        "- Use intent='check_error' if the student shares an attempt/claim to verify.\n"
        "- Use intent='calculation' and needs_math_verification=true for numeric calculations.\n"
        "- Translate Vietnamese academic terms into standard English in english_query."
    )

    try:
        resp = await ai_service.chat(
            ChatRequest(
                system_prompt=system_prompt,
                messages=[
                    ChatMessage(
                        role="user",
                        content=f"Subject: {subject_name}\nStudent query: {query}",
                    )
                ],
                temperature=0.0,
                max_tokens=180,
                enable_thinking=False,
            )
        )
        data = _extract_json_object(resp.reply)
        if not data:
            return fallback

        raw_intent = str(data.get("intent", "")).strip().lower()
        intent: IntentType = raw_intent if raw_intent in _VALID_INTENTS else fallback.intent
        # Strong heuristic guard for explicit Vietnamese hint / error requests
        if _HINT_PATTERNS.search(query):
            intent = "hint"
        elif _ERROR_PATTERNS.search(query):
            intent = "check_error"

        eng_q = str(data.get("english_query", "")).strip() or fallback.english_query
        topic_hint = str(data.get("topic_hint", "")).strip().lower()[:48]
        needs_math = bool(data.get("needs_math_verification", fallback.needs_math_verification))
        if intent == "calculation":
            needs_math = True
        if intent in {"hint", "check_error"}:
            needs_math = False

        return QueryAnalysis(
            original_query=query,
            intent=intent,
            english_query=eng_q,
            topic_hint=topic_hint,
            pedagogical_move=_intent_to_pedagogy_move(intent),
            needs_math_verification=needs_math,
            is_vietnamese=fallback.is_vietnamese,
        )
    except Exception as exc:
        logger.warning("Query analysis fell back to heuristics: %s", exc)
        return fallback
