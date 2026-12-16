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
_VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]"
)
_ASCII_WORD_RE = re.compile(r"[a-zA-Z]{2,}")
_EN_PROSE_WORDS = {
    "what", "why", "how", "when", "where", "which", "who",
    "explain", "describe", "define", "compare", "calculate", "compute",
    "derive", "prove", "show", "find", "give", "tell", "help", "check",
    "difference", "between", "does", "do", "did", "can", "could", "should",
    "would", "is", "are", "was", "were", "the", "this", "that", "these",
    "those", "please", "about", "using", "with", "from", "into", "your",
    "my", "me", "answer", "question", "example", "step",
}
_VI_UNACCENTED_WORDS = {
    "la", "gi", "khong", "ko", "nhu", "nao", "tai", "sao", "vi",
    "tinh", "giai", "thich", "giup", "em", "ban", "cua", "trong", "va",
    "cho", "voi", "thi", "co", "khac", "nhau", "dum", "sai", "dung",
    "bao", "nhieu", "hay", "hoac", "duoc", "dc", "neu", "khi", "tu",
}
_PURE_ARITHMETIC_RE = re.compile(r"^\s*[\d\s+\-*/=().,^?:]+\s*$")
_CHITCHAT_RE = re.compile(
    r"^\s*(xin\s+ch[aà]o|ch[aà]o(?:\s+b[ạa]n|\s+th[ầa]y|\s+c[ôo])?|hi+|hello|hey|alo|test|ok|c[ảa]m\s+[ơo]n|thanks?)[\s!?.]*$",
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
    in_subject_scope: bool = True


def _detect_vietnamese(text: str) -> bool:
    """Default to Vietnamese unless the query is clearly English prose."""
    low = text.lower()
    if _VI_DIACRITIC_RE.search(low):
        return True
    words = _ASCII_WORD_RE.findall(low)
    if not words:
        # Pure numbers, arithmetic, or math symbols (e.g. "1+1=2") -> reply in Vietnamese
        return True
    word_set = set(words)
    vi_hits = len(word_set & _VI_UNACCENTED_WORDS)
    en_hits = len(word_set & _EN_PROSE_WORDS)
    if vi_hits > 0 and vi_hits >= en_hits:
        return True
    if en_hits >= 2 or (en_hits == 1 and len(words) >= 3 and vi_hits == 0):
        return False
    return True


def _is_obvious_out_of_scope(query: str) -> bool:
    stripped = query.strip()
    if not stripped:
        return True
    if _PURE_ARITHMETIC_RE.match(stripped):
        return True
    if _CHITCHAT_RE.match(stripped):
        return True
    return False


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
    out_of_scope = _is_obvious_out_of_scope(query)
    intent, needs_math = ("concept", False) if out_of_scope else _rule_based_intent(query)
    return QueryAnalysis(
        original_query=query,
        intent=intent,
        english_query=query,
        topic_hint="",
        pedagogical_move=_intent_to_pedagogy_move(intent),
        needs_math_verification=needs_math,
        is_vietnamese=_detect_vietnamese(query),
        in_subject_scope=not out_of_scope,
    )


async def analyze_query(
    query: str,
    subject_name: str,
    ai_service: AIService,
    use_llm: bool = True,
) -> QueryAnalysis:
    """Classify student intent and produce a concise English query for cross-lingual BM25."""
    fallback = heuristic_analyze(query)
    if not use_llm or not fallback.in_subject_scope:
        return fallback

    system_prompt = (
        "You are a fast query analyzer for a university AI tutoring RAG system. "
        "Return ONLY valid JSON with no markdown or extra commentary:\n"
        '{"intent": "concept|formula|calculation|derivation|hint|check_error", '
        '"english_query": "concise technical English search query for BM25", '
        '"topic_hint": "short snake_case topic tag", '
        '"needs_math_verification": true_or_false, '
        '"in_subject_scope": true_or_false}\n'
        "Rules:\n"
        "- Use intent='hint' if the student asks for a hint without revealing the full answer.\n"
        "- Use intent='check_error' if the student shares an attempt/claim to verify.\n"
        "- Use intent='calculation' and needs_math_verification=true for numeric calculations.\n"
        "- Translate Vietnamese academic terms into standard English in english_query.\n"
        "- Set in_subject_scope=true if the question is about AI, Machine Learning, "
        "Deep Learning, NLP/LLM, math used in AI, or claims about the course textbook.\n"
        "- Set in_subject_scope=false ONLY for casual greetings, elementary arithmetic "
        "(like 1+1=2), or everyday topics unrelated to AI/CS (weather, cooking, sports)."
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
        in_scope = bool(data.get("in_subject_scope", True))
        needs_math = bool(data.get("needs_math_verification", fallback.needs_math_verification))
        if not in_scope:
            needs_math = False
        elif intent == "calculation":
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
            in_subject_scope=in_scope,
        )
    except Exception as exc:
        logger.warning("Query analysis fell back to heuristics: %s", exc)
        return fallback
