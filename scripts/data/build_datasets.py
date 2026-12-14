"""Build Dual-Retrieval datasets (knowledge_chunks, persona_exemplars) + MathDial pedagogy moves.

Usage:
    uv run python -m scripts.data.build_datasets
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from typing import Any

from scripts.data.fetch_sources import RAW_DIR, load_subject_configs
from scripts.data.parse_and_clean import PROCESSED_DIR

TARGET_CHARS = 1800  # ~420-480 tokens
MAX_CHARS = 2600     # hard ceiling unless a single atomic math/code block exceeds it
OVERLAP_CHARS = 240  # ~60 tokens
MIN_CHUNK_CHARS = 160

_NOTATION_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("theta", re.compile(r"\\theta|θ|h_\\theta|J\(\\theta\)")),
    ("w_b_hyperplane", re.compile(r"\\mathbf\{w\}|w\^T|w\^\\top|\\vec\{w\}")),
    ("gradient_nabla", re.compile(r"\\nabla|∇|\\partial|∂")),
    ("loss_J", re.compile(r"J\([^\)]*\)|\\mathcal\{L\}|\\ell\(")),
    ("softmax_sigma", re.compile(r"\\sigma|sigmoid|softmax")),
    ("attention_QKV", re.compile(r"QK\^|Query|Key|Value|\\sqrt\{d_k\}")),
    ("probability_P", re.compile(r"P\([^\)]+\|[^\)]+\)|p\([^\)]+;")),
    ("margin_gamma", re.compile(r"\\gamma|margin|functional margin|geometric margin", re.I)),
    ("learning_rate_alpha", re.compile(r"\\alpha|\\eta|learning rate", re.I)),
    ("kernel_K", re.compile(r"K\([^,]+,[^)]+\)|\\phi\(|\\Phi\(")),
]

_FORMULA_RE = re.compile(
    r"(\$\$[\s\S]+?\$\$|\$[^$\n]{3,}\$|\\frac\{|\\sum|\\nabla|\\partial|\\theta|"
    r"\\mathbf\{|\\sigma|arg\s*max|arg\s*min|[a-zA-Z]\([a-zA-Z0-9_,\s]+\)\s*=)"
)

_TEACHING_STYLE_MARKERS = re.compile(
    r"\b(intuitively|intuition|for example|suppose|consider|notice that|recall that|"
    r"why\?|question:|answer:|let us|let's|step \d|in other words|geometrically|"
    r"think of|analogous|summary|motivation|observe that|in practice)\b",
    re.IGNORECASE,
)


def estimate_tokens(text: str) -> int:
    return max(1, round(len(text) / 4.0))


def detect_notations(text: str) -> list[str]:
    return [name for name, pat in _NOTATION_PATTERNS if pat.search(text)]


def split_into_atomic_blocks(text: str) -> list[str]:
    """Split text into paragraphs while keeping fenced code and $$...$$ math blocks intact."""
    blocks: list[str] = []
    lines = text.splitlines()
    buf: list[str] = []
    in_code = False
    in_math = False

    def flush_buf() -> None:
        block = "\n".join(buf).strip()
        if block:
            blocks.append(block)
        buf.clear()

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if not in_code:
                flush_buf()
                in_code = True
                buf.append(line)
            else:
                buf.append(line)
                in_code = False
                flush_buf()
            continue

        if in_code:
            buf.append(line)
            continue

        if stripped == "$$":
            if not in_math:
                flush_buf()
                in_math = True
                buf.append(line)
            else:
                buf.append(line)
                in_math = False
                flush_buf()
            continue

        if in_math:
            buf.append(line)
            continue

        if stripped == "":
            flush_buf()
        else:
            buf.append(line)

    flush_buf()
    return blocks


def chunk_section(text: str) -> list[str]:
    """Structure-aware chunker preserving atomic math/code blocks with paragraph overlap."""
    blocks = split_into_atomic_blocks(text)
    if not blocks:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for block in blocks:
        b_len = len(block)
        # If adding this block exceeds target and we already have content, emit chunk
        if current and (current_len + b_len + 2 > TARGET_CHARS) and current_len >= 600:
            chunks.append("\n\n".join(current))
            # Keep tail overlap (prefer non-code paragraph within OVERLAP_CHARS)
            overlap: list[str] = []
            ov_len = 0
            for prev in reversed(current):
                if prev.startswith("```"):
                    break
                if ov_len + len(prev) <= OVERLAP_CHARS or not overlap:
                    if len(prev) <= MAX_CHARS // 2:
                        overlap.insert(0, prev)
                        ov_len += len(prev)
                else:
                    break
            current = overlap
            current_len = sum(len(x) for x in current)

        current.append(block)
        current_len += b_len + 2

        if current_len >= MAX_CHARS:
            chunks.append("\n\n".join(current))
            current = []
            current_len = 0

    if current:
        tail = "\n\n".join(current)
        if chunks and len(tail) < MIN_CHUNK_CHARS:
            chunks[-1] = chunks[-1] + "\n\n" + tail
        elif len(tail) >= MIN_CHUNK_CHARS:
            chunks.append(tail)

    return chunks


def classify_content_type(section: str, text: str, has_formula: bool, has_code: bool) -> str:
    sec_low = section.lower()
    txt_low = text.lower()
    if "exercise" in sec_low:
        return "exercise"
    if "example" in sec_low or "for example" in txt_low or "suppose we have" in txt_low:
        return "worked_example"
    if has_code and text.count("```") >= 2:
        return "code_example"
    if has_formula and any(
        k in txt_low for k in ("derive", "proof", "theorem", "gradient", "minimize", "maximize")
    ):
        return "derivation"
    return "theory"


def classify_exemplar_intent(content_type: str, text: str) -> str:
    low = text.lower()
    if content_type == "worked_example":
        return "worked_example"
    if content_type == "code_example":
        return "code_walkthrough"
    if any(k in low for k in ("intuitively", "intuition", "geometrically", "imagine", "think of")):
        return "intuition"
    if content_type == "derivation":
        return "derivation"
    if _FORMULA_RE.search(text):
        return "formula"
    return "concept"


def teaching_style_score(text: str, has_formula: bool, content_type: str) -> float:
    """Score how informative a passage is as a few-shot lecturer persona exemplar."""
    score = 0.0
    markers = len(_TEACHING_STYLE_MARKERS.findall(text))
    score += min(markers, 5) * 1.5
    if has_formula:
        score += 2.0
    if content_type in {"worked_example", "derivation"}:
        score += 2.0
    elif content_type == "code_example":
        score += 1.0
    # Prefer well-proportioned prose (500..1900 chars), penalize reference/bibliography chunks
    if 500 <= len(text) <= 1900:
        score += 2.0
    low = text.lower()
    if low.count("http") > 2 or "references" in low[:40] or "exercises" in low[:30]:
        score -= 5.0
    return score


def build_subject_datasets(
    cfg: dict[str, Any],
    max_exemplars_per_persona: int = 60,
) -> dict[str, Any]:
    subject_id = cfg["subject_id"]
    sub_dir = PROCESSED_DIR / subject_id
    parsed_path = sub_dir / "parsed_docs.jsonl"
    if not parsed_path.exists():
        raise FileNotFoundError(f"Run parse_and_clean first: missing {parsed_path}")

    knowledge_chunks: list[dict[str, Any]] = []
    persona_candidates: dict[str, list[tuple[float, dict[str, Any]]]] = defaultdict(list)

    with parsed_path.open("r", encoding="utf-8") as f:
        docs = [json.loads(line) for line in f if line.strip()]

    for doc in docs:
        chunks = chunk_section(doc["text"])
        for c_idx, chunk_text in enumerate(chunks):
            has_formula = bool(_FORMULA_RE.search(chunk_text))
            has_code = "```" in chunk_text
            notations = detect_notations(chunk_text)
            content_type = classify_content_type(doc["section"], chunk_text, has_formula, has_code)
            chunk_id = f"{doc['doc_id']}__c{c_idx:02d}"

            record = {
                "chunk_id": chunk_id,
                "subject_id": subject_id,
                "source_id": doc["source_id"],
                "source_title": doc["source_title"],
                "source_url": doc["source_url"],
                "author_style": doc["author_style"],
                "language": doc["language"],
                "chapter": doc["chapter"],
                "section": doc["section"],
                "page_start": doc["page_start"],
                "page_end": doc["page_end"],
                "topic_tags": sorted({doc["topic"]}),
                "content_type": content_type,
                "has_formula": has_formula,
                "has_code": has_code,
                "notations_detected": notations,
                "char_len": len(chunk_text),
                "token_est": estimate_tokens(chunk_text),
                "content": chunk_text,
            }
            knowledge_chunks.append(record)

            # Score for persona exemplar bank (diverse across topics & intents)
            if content_type != "exercise" and len(chunk_text) >= 350:
                score = teaching_style_score(chunk_text, has_formula, content_type)
                if score >= 3.0:
                    intent = classify_exemplar_intent(content_type, chunk_text)
                    exemplar = {
                        "exemplar_id": f"ex__{chunk_id}",
                        "persona_id": doc["author_style"],
                        "subject_id": subject_id,
                        "source_id": doc["source_id"],
                        "source_ref": {
                            "title": doc["source_title"],
                            "chapter": doc["chapter"],
                            "section": doc["section"],
                            "page_start": doc["page_start"],
                            "page_end": doc["page_end"],
                            "url": doc["source_url"],
                        },
                        "topic_tags": record["topic_tags"],
                        "intent": intent,
                        "content_type": content_type,
                        "notations_used": notations,
                        "style_score": round(score, 2),
                        "token_est": record["token_est"],
                        "content": chunk_text,
                    }
                    persona_candidates[doc["author_style"]].append((score, exemplar))

    # Select top balanced exemplars per persona (ensuring topic & intent diversity)
    persona_exemplars: list[dict[str, Any]] = []
    for _persona_id, scored_list in sorted(persona_candidates.items()):
        scored_list.sort(key=lambda pair: pair[0], reverse=True)
        selected: list[dict[str, Any]] = []
        topic_counts: Counter[str] = Counter()
        max_per_topic = max(6, max_exemplars_per_persona // 5)

        for _, ex in scored_list:
            topic = ex["topic_tags"][0]
            if topic_counts[topic] >= max_per_topic:
                continue
            selected.append(ex)
            topic_counts[topic] += 1
            if len(selected) >= max_exemplars_per_persona:
                break
        # Fill remaining quota if topic cap was conservative
        if len(selected) < max_exemplars_per_persona:
            seen_ids = {x["exemplar_id"] for x in selected}
            for _, ex in scored_list:
                if ex["exemplar_id"] not in seen_ids:
                    selected.append(ex)
                    seen_ids.add(ex["exemplar_id"])
                if len(selected) >= max_exemplars_per_persona:
                    break
        persona_exemplars.extend(selected)

    kb_path = sub_dir / "knowledge_chunks.jsonl"
    ex_path = sub_dir / "persona_exemplars.jsonl"

    with kb_path.open("w", encoding="utf-8") as f:
        for rec in knowledge_chunks:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ex_path.open("w", encoding="utf-8") as f:
        for rec in persona_exemplars:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(
        f"[{subject_id}] Built {len(knowledge_chunks)} knowledge chunks & "
        f"{len(persona_exemplars)} persona exemplars."
    )
    return {
        "knowledge_chunks": len(knowledge_chunks),
        "persona_exemplars": len(persona_exemplars),
    }


def build_mathdial_pedagogy(max_per_move: int = 200) -> int:
    """Extract balanced teacher tutoring moves (focus, probing, telling, generic) from MathDial."""
    raw_dir = RAW_DIR / "pedagogy" / "mathdial"
    if not raw_dir.exists():
        return 0

    move_re = re.compile(r"^Teacher:\s*\((focus|probing|telling|generic)\)\s*(.+)$", re.I | re.S)
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for split_file in ("mathdial_test.jsonl", "mathdial_train.jsonl"):
        path = raw_dir / split_file
        if not path.exists():
            continue
        split_name = "test" if "test" in split_file else "train"
        with path.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                turns = [t.strip() for t in row.get("conversation", "").split("|EOM|") if t.strip()]
                prev_student = ""
                for turn_idx, turn in enumerate(turns):
                    if turn.startswith("Student:"):
                        prev_student = turn[len("Student:") :].strip()
                        continue
                    m = move_re.match(turn)
                    if not m:
                        continue
                    move = m.group(1).lower()
                    utterance = m.group(2).strip()
                    if len(utterance) < 25 or len(buckets[move]) >= max_per_move:
                        continue
                    if move != "generic" and not prev_student:
                        continue
                    buckets[move].append(
                        {
                            "move_id": (
                                f"mathdial_{split_name}_{row.get('qid')}_"
                                f"s{row.get('scenario', 0)}_{turn_idx}"
                            ),
                            "move_type": move,
                            "split": split_name,
                            "student_confusion": row.get("teacher_described_confusion", ""),
                            "problem_question": row.get("question", ""),
                            "student_utterance": prev_student,
                            "teacher_response": utterance,
                            "source": "eth-nlped/mathdial (CC BY 4.0)",
                        }
                    )

    out_dir = PROCESSED_DIR / "pedagogy"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "mathdial_moves.jsonl"
    all_moves = [
        item for move in ("focus", "probing", "telling", "generic") for item in buckets[move]
    ]

    with out_path.open("w", encoding="utf-8") as f:
        for item in all_moves:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    counts = {k: len(v) for k, v in buckets.items()}
    print(f"[pedagogy/mathdial] Built {len(all_moves)} balanced tutoring moves: {counts}")
    return len(all_moves)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build chunked knowledge & persona datasets.")
    parser.add_argument("--subject", default=None, help="Optional subject_id filter.")
    parser.add_argument("--max-exemplars", type=int, default=60, help="Max exemplars per persona.")
    args = parser.parse_args()

    configs = load_subject_configs(args.subject)
    for cfg in configs:
        build_subject_datasets(cfg, max_exemplars_per_persona=args.max_exemplars)
    if args.subject is None:
        build_mathdial_pedagogy(max_per_move=200)


if __name__ == "__main__":
    main()
