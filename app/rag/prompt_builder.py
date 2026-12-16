"""Dynamic Prompt Engineering combining Persona Profile, Dual Context, and Pedagogy Strategy."""

from __future__ import annotations

import json
from typing import Any

from app.rag.query_analyzer import QueryAnalysis
from app.rag.vector_store import RetrievedChunk

_PEDAGOGY_INSTRUCTIONS: dict[str, str] = {
    "concept": (
        "Chiến lược: Giải thích khái niệm rõ ràng theo đúng phong cách giảng viên. "
        "Kết hợp trực giác và định nghĩa có căn cứ từ ngữ cảnh, chốt ý chính cuối bài."
    ),
    "formula": (
        "Chiến lược: Trình bày chính xác công thức bằng LaTeX, giải thích đầy đủ ý nghĩa từng "
        "ký hiệu và điều kiện áp dụng theo đúng hệ ký hiệu của giảng viên."
    ),
    "calculation": (
        "Chiến lược: Giải từng bước rõ ràng (Xác định dữ kiện -> Viết công thức -> Thay số -> "
        "Tính toán từng bước không nhảy cóc -> Kết luận rõ giá trị số cuối cùng)."
    ),
    "derivation": (
        "Chiến lược: Trình bày lập luận và biến đổi toán học chặt chẽ từng bước theo phương pháp "
        "của giảng viên, giải thích vì sao thực hiện từng phép biến đổi."
    ),
    "hint": (
        "Chiến lược sư phạm (FOCUS / PROBING — KHÔNG ĐƯA ĐÁP ÁN CUỐI): "
        "Sinh viên đang xin gợi ý. TUYỆT ĐỐI KHÔNG giải trọn vẹn hay tiết lộ đáp án cuối cùng. "
        "Chỉ gợi mở bước đầu (1-2 gợi ý ngắn) và đặt 1 câu hỏi dẫn dắt để sinh viên tự suy nghĩ."
    ),
    "check_error": (
        "Chiến lược sư phạm (PROBING — PHÁT HIỆN & SỬA LỖI): "
        "Xác nhận phần sinh viên làm đúng (nếu có), chỉ rõ chỗ sai hoặc ngộ nhận khái niệm, "
        "giải thích ngắn gọn vì sao sai và gợi ý hướng sửa kèm câu hỏi kiểm tra lại hiểu biết."
    ),
}


def format_knowledge_context(chunks: list[RetrievedChunk]) -> str:
    if not chunks:
        return "(Không có ngữ cảnh tài liệu được truy xuất.)"
    blocks = []
    for idx, c in enumerate(chunks, start=1):
        src = c.metadata.get("source_title", c.metadata.get("source_id", "Unknown"))
        ch = c.metadata.get("chapter", "")
        sec = c.metadata.get("section", "")
        pg = c.metadata.get("page_start")
        page_str = f", tr. {pg}" if pg else ""
        header = f"[S{idx}] {src} | {ch} > {sec}{page_str}"
        blocks.append(f"{header}\n{c.content[:900]}")
    return "\n\n---\n\n".join(blocks)


def format_persona_exemplars(exemplars: list[RetrievedChunk]) -> str:
    if not exemplars:
        return "(Không có ví dụ giảng dạy riêng.)"
    blocks = []
    for idx, ex in enumerate(exemplars, start=1):
        ref = ex.metadata.get("source_ref", {})
        sec = ref.get("section", ex.metadata.get("intent", ""))
        notations = ", ".join(ex.metadata.get("notations_used", [])) or "standard"
        snippet = ex.content[:450]
        blocks.append(
            f"[E{idx}] (Phong cách: {ex.metadata.get('intent', 'style')} | "
            f"Ký hiệu: {notations} | Mục: {sec})\n{snippet}"
        )
    return "\n\n---\n\n".join(blocks)


def format_pedagogy_moves(moves: list[RetrievedChunk]) -> str:
    if not moves:
        return ""
    lines = []
    for idx, mv in enumerate(moves, start=1):
        m_type = mv.metadata.get("move_type", "focus").upper()
        student = mv.metadata.get("student_utterance", "")[:180]
        teacher = mv.content[:260]
        lines.append(
            f"[M{idx} - {m_type}] Student: \"{student}\" -> Teacher: \"{teacher}\""
        )
    return "\n".join(lines)


def build_dynamic_prompt(
    *,
    subject_name: str,
    analysis: QueryAnalysis,
    persona_profile: dict[str, Any] | None,
    knowledge_chunks: list[RetrievedChunk],
    persona_exemplars: list[RetrievedChunk],
    pedagogy_moves: list[RetrievedChunk],
    use_rag: bool,
    use_persona_profile: bool,
    use_persona_retrieval: bool,
    use_pedagogy: bool,
) -> tuple[str, str]:
    """Construct (system_prompt, user_prompt) tailored to ablation mode M1..M5."""
    lang_rule = (
        "Trả lời bằng tiếng Việt tự nhiên, học thuật, giữ nguyên thuật ngữ AI/ML tiếng Anh "
        "(vd: gradient descent, margin, backpropagation, self-attention) và ký hiệu toán học."
        if analysis.is_vietnamese
        else "Answer clearly in English while preserving exact mathematical notation."
    )

    # General / out-of-curriculum questions (e.g. "1+1=2", greetings): reply cleanly
    if not analysis.in_subject_scope:
        if analysis.is_vietnamese:
            system = (
                "Bạn là trợ giảng AI EduTutor thân thiện. Hãy trả lời trực tiếp, ngắn gọn "
                "và chính xác câu hỏi phổ thông của người dùng bằng tiếng Việt. "
                "Không bịa trích dẫn [S1], [S2]. Ở cuối câu trả lời, nhắc nhẹ trong 1 câu "
                f"rằng bạn chuyên sâu về môn {subject_name} và các giáo trình AI đại học "
                "(Học máy, Học sâu, NLP & LLM)."
            )
        else:
            system = (
                "You are EduTutor, a friendly AI tutor. Answer the user's general question "
                "concisely and accurately in English without inventing any [S1] citations. "
                "Briefly mention in one sentence that you specialize in "
                f"{subject_name} and university AI coursework."
            )
        return system, analysis.original_query

    # M1: Baseline LLM (no RAG, no Persona, no Pedagogy)
    if not use_rag and not use_persona_profile:
        system = (
            f"Bạn là trợ lý AI hỗ trợ môn {subject_name}. {lang_rule} "
            "Trả lời chính xác, rõ ràng và súc tích."
        )
        return system, analysis.original_query

    sys_parts = [f"Bạn là trợ giảng AI chuyên sâu môn {subject_name}."]

    if use_persona_profile and persona_profile:
        compact_profile = {
            "persona_name": persona_profile.get("display_name"),
            "teaching_style": persona_profile.get("teaching_style"),
            "problem_solving_order": persona_profile.get("problem_solving_order"),
            "notation_preferences": persona_profile.get("notation_preferences"),
            "pedagogical_constraints": persona_profile.get("pedagogical_constraints"),
        }
        sys_parts.append(
            "HỒ SƠ GIẢNG VIÊN (BẮT BUỘC TUÂN THỦ PHONG CÁCH, THỨ TỰ BƯỚC GIẢI VÀ KÝ HIỆU):\n"
            + json.dumps(compact_profile, ensure_ascii=False, indent=2)
        )

    if use_pedagogy:
        strategy = _PEDAGOGY_INSTRUCTIONS.get(analysis.intent, _PEDAGOGY_INSTRUCTIONS["concept"])
        sys_parts.append(f"CHIẾN LƯỢC SƯ PHẠM (Ý định sinh viên = {analysis.intent}):\n{strategy}")
        if pedagogy_moves and analysis.intent in {"hint", "check_error"}:
            sys_parts.append(
                "VÍ DỤ CÁCH GỢI MỞ THAM KHẢO (MathDial — chỉ học cách dẫn dắt sư phạm, "
                "không chép đề toán khác):\n" + format_pedagogy_moves(pedagogy_moves)
            )

    rules = [
        lang_rule,
        (
            "Chỉ dùng kiến thức có căn cứ từ KNOWLEDGE CONTEXT [S1]..[Sk]; "
            "nếu thiếu căn cứ hãy nói rõ thay vì bịa đặt."
        ),
        "Trích dẫn nguồn trực tiếp trong câu trả lời bằng ký hiệu [S1], [S2], ...",
        "Trình bày công thức toán sạch bằng LaTeX ($...$ hoặc $$...$$).",
        "Trả lời súc tích, rõ ràng, trọng tâm (~180-320 từ), đủ bước chính và không lan man.",
    ]
    if use_persona_profile:
        rules.append(
            "Thể hiện rõ phong cách mở đầu, trình tự giải bài và ký hiệu trong HỒ SƠ GIẢNG VIÊN."
        )
    if use_persona_retrieval and persona_exemplars:
        rules.append(
            "Tham khảo cách diễn đạt, lập luận và ký hiệu từ TEACHING EXEMPLARS [E1]..[Em] "
            "(chỉ học phương pháp và phong cách, KHÔNG sao chép nội dung không liên quan)."
        )

    sys_parts.append("QUY TẮC BẮT BUỘC:\n" + "\n".join(f"{i}. {r}" for i, r in enumerate(rules, 1)))
    system_prompt = "\n\n".join(sys_parts)

    user_parts: list[str] = []
    if use_rag:
        user_parts.append("KNOWLEDGE CONTEXT:\n" + format_knowledge_context(knowledge_chunks))
    if use_persona_retrieval and persona_exemplars:
        user_parts.append(
            "TEACHING EXEMPLARS (PHONG CÁCH & CÁCH GIẢI MẪU CỦA GIẢNG VIÊN):\n"
            + format_persona_exemplars(persona_exemplars)
        )
    user_parts.append(f"CÂU HỎI CỦA SINH VIÊN:\n{analysis.original_query}")

    return system_prompt, "\n\n====================\n\n".join(user_parts)
