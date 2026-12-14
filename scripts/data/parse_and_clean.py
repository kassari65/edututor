"""Parse and clean raw PDF, HTML+MathJax, and Markdown sources into normalized JSONL documents.

Usage:
    uv run python -m scripts.data.parse_and_clean
    uv run python -m scripts.data.parse_and_clean --subject machine_learning
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pymupdf
from bs4 import BeautifulSoup, NavigableString, Tag

from scripts.data.fetch_sources import RAW_DIR, REPO_ROOT, load_subject_configs

PROCESSED_DIR = REPO_ROOT / "data" / "processed"

_LIGATURES = {
    "\ufb00": "ff",
    "\ufb01": "fi",
    "\ufb02": "fl",
    "\ufb03": "ffi",
    "\ufb04": "ffl",
    "\u2212": "-",
    "\u2013": "-",
    "\u2014": "--",
    "\u2018": "'",
    "\u2019": "'",
    "\u201c": '"',
    "\u201d": '"',
    "\u00a0": " ",
}


def normalize_text(text: str) -> str:
    for src, dst in _LIGATURES.items():
        text = text.replace(src, dst)
    # Fix soft-hyphenated line wraps in PDFs: "regres-\nsion" -> "regression"
    text = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", text)
    # Collapse >2 blank lines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _toc_lookup(toc: list[list[Any]], page_num: int) -> tuple[str, str]:
    """Return (chapter, section) active at 1-indexed page_num from PDF TOC."""
    chapter = ""
    section = ""
    for level, title, start_page in toc:
        if start_page <= page_num:
            clean_title = " ".join(str(title).split())
            if level <= 2:
                chapter = clean_title
                section = clean_title
            else:
                section = clean_title
        else:
            break
    return chapter, section


def parse_pdf(
    path: Path,
    source_meta: dict[str, Any],
    item_meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Extract clean page-grouped sections from a PDF while preserving page numbers."""
    doc = pymupdf.open(path)
    toc = doc.get_toc()
    total_pages = len(doc)

    page_ranges = source_meta.get("pdf_page_ranges")
    if page_ranges:
        selected_pages: list[int] = []
        for start_p, end_p in page_ranges:
            selected_pages.extend(range(max(1, start_p), min(total_pages, end_p) + 1))
    else:
        limit = source_meta.get("pdf_page_limit") or total_pages
        selected_pages = list(range(1, min(total_pages, limit) + 1))

    # Group consecutive pages that belong to the same TOC section
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    for page_num in selected_pages:
        page = doc[page_num - 1]
        blocks = sorted(page.get_text("blocks"), key=lambda b: (round(b[1], 1), round(b[0], 1)))
        raw_parts = [b[4] for b in blocks if b[6] == 0 and b[4].strip()]
        raw_text = "\n\n".join(raw_parts)
        lines = [line.rstrip() for line in raw_text.splitlines()]
        # Strip standalone header/footer page numbers
        filtered: list[str] = []
        for idx, line in enumerate(lines):
            stripped = line.strip()
            if (idx < 2 or idx >= len(lines) - 2) and re.fullmatch(r"\d{1,3}", stripped):
                continue
            if re.fullmatch(r"CS\s*224[nN].*|CS\s*229.*", stripped) and idx < 2:
                continue
            filtered.append(line)

        cleaned = normalize_text("\n".join(filtered))
        if len(cleaned) < 80:
            continue

        chapter, section = _toc_lookup(toc, page_num)
        if not chapter:
            chapter = item_meta.get("topic") or path.stem
        if not section:
            section = chapter

        if (
            current is not None
            and current["chapter"] == chapter
            and current["section"] == section
        ):
            current["text"] += "\n\n" + cleaned
            current["page_end"] = page_num
        else:
            if current is not None:
                sections.append(current)
            current = {
                "chapter": chapter,
                "section": section,
                "page_start": page_num,
                "page_end": page_num,
                "text": cleaned,
                "topic": item_meta.get("topic") or _infer_topic(chapter + " " + section),
            }

    if current is not None:
        sections.append(current)

    doc.close()
    return sections


def _html_node_to_markdown(node: Tag | NavigableString) -> str:
    if isinstance(node, NavigableString):
        return str(node)
    if not isinstance(node, Tag):
        return ""
    name = node.name.lower()
    if name in {"script", "style", "iframe", "noscript", "nav"}:
        # Preserve raw math/tex scripts if present
        if name == "script" and "math/tex" in (node.get("type") or ""):
            tex = node.get_text().strip()
            if "display" in (node.get("type") or ""):
                return f"\n\n$$\n{tex}\n$$\n\n"
            return f"${tex}$"
        return ""
    if name in {"img"}:
        return ""
    if node.get("id") == "back_link":
        return ""
    if name == "div" and node.get_text(strip=True).lower() in {"previous", "next"}:
        return ""

    inner = "".join(_html_node_to_markdown(child) for child in node.children)
    if name in {"h1", "h2"}:
        return f"\n\n## {inner.strip()}\n\n"
    if name in {"h3", "h4"}:
        return f"\n\n### {inner.strip()}\n\n"
    if name == "p":
        return f"\n\n{inner.strip()}\n\n"
    if name == "br":
        return "\n"
    if name == "li":
        return f"\n- {inner.strip()}"
    if name in {"ul", "ol"}:
        return f"\n{inner}\n"
    if name == "pre":
        return f"\n\n```\n{node.get_text()}\n```\n\n"
    if name == "code":
        return f"`{node.get_text().strip()}`"
    if name in {"b", "strong"}:
        return f"**{inner.strip()}**" if inner.strip() else ""
    if name in {"i", "em"}:
        return f"*{inner.strip()}*" if inner.strip() else ""
    return inner


def parse_html_mathjax(
    path: Path,
    source_meta: dict[str, Any],
    item_meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Parse Cornell CS4780 HTML lectures while preserving MathJax LaTeX equations."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    soup = BeautifulSoup(raw, "html.parser")

    title_tag = soup.find("h2") or soup.find("title")
    chapter = title_tag.get_text(" ", strip=True) if title_tag else path.stem
    body = soup.body or soup

    md = _html_node_to_markdown(body)
    # Normalize MathJax delimiters \( ... \) -> $...$ and \[ ... \] -> $$...$$
    md = re.sub(r"\\\((.+?)\\\)", r"$\1$", md, flags=re.DOTALL)
    md = re.sub(r"\\\[(.+?)\\\]", r"\n$$\n\1\n$$\n", md, flags=re.DOTALL)
    # Remove leftover video link lines
    md = re.sub(r"(?im)^\s*video\s*[IVX0-9]*\s*$", "", md)
    md = re.sub(r"[ \t]+\n", "\n", md)
    md = normalize_text(md)

    return _split_markdown_by_headings(
        md,
        default_chapter=chapter,
        default_topic=item_meta.get("topic") or _infer_topic(chapter),
    )


def _strip_d2l_non_pytorch_tabs(text: str) -> str:
    """Keep prose + PyTorch/all tabs in D2L markdown; drop mxnet/tf/jax/paddle duplicates."""
    lines = text.splitlines()
    out: list[str] = []
    in_code = False
    code_buf: list[str] = []
    code_header = ""

    for line in lines:
        if not in_code and line.strip().startswith("```"):
            in_code = True
            code_header = line.strip()
            code_buf = []
            continue
        if in_code:
            if line.strip().startswith("```"):
                in_code = False
                block = "\n".join(code_buf)
                # Drop JSON notebook outputs & non-PyTorch framework tabs
                if ".output" in code_header:
                    continue
                tab_match = re.search(r"#@tab\s+([^\n]+)", block)
                if tab_match:
                    tabs = {t.strip().lower() for t in tab_match.group(1).split(",")}
                    if "pytorch" not in tabs and "all" not in tabs:
                        continue
                # Strip D2L magic comments inside kept code blocks
                cleaned_code = "\n".join(
                    ln
                    for ln in code_buf
                    if not ln.strip().startswith(("#@tab", "#@save", "%matplotlib"))
                ).strip()
                if cleaned_code:
                    out.append("```python")
                    out.append(cleaned_code)
                    out.append("```")
                continue
            code_buf.append(line)
        else:
            out.append(line)

    return "\n".join(out)


def parse_markdown(
    path: Path,
    source_meta: dict[str, Any],
    item_meta: dict[str, Any],
) -> list[dict[str, Any]]:
    """Clean CS231n and D2L Markdown+LaTeX files into structured sections."""
    text = path.read_text(encoding="utf-8", errors="ignore")

    # Strip YAML frontmatter (CS231n)
    text = re.sub(r"^---\n.*?\n---\n", "", text, count=1, flags=re.DOTALL)
    # Strip D2L duplicate framework code tabs & outputs
    if "d2l" in source_meta["source_id"]:
        text = _strip_d2l_non_pytorch_tabs(text)

    # Strip HTML anchors, divs, images, Sphinx directives
    text = re.sub(r"<a\s+name=[^>]+></a>", "", text)
    text = re.sub(r"<div\b[^>]*>.*?</div>", "", text, flags=re.DOTALL)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", "", text)
    text = re.sub(r"(?m)^:label:`[^`]+`\s*$", "", text)
    text = re.sub(r"(?m)^\.\.\s+(?:raw|figure|image)::.*$", "", text)
    # Convert Sphinx inline math & references cleanly
    text = re.sub(r":math:`([^`]+)`", r"$\1$", text)
    text = re.sub(r":(?:numref|eqref|ref):`([^`]+)`", r"[\1]", text)
    text = re.sub(r":cite:`([^`]+)`", r"(\1)", text)
    # Strip CS231n Table of Contents block
    text = re.sub(
        r"Table of Contents:\s*\n(?:\s*-\s*\[[^\]]+\]\(#[^)]+\)\s*\n)+",
        "",
        text,
        flags=re.IGNORECASE,
    )
    # Strip trailing D2L Discussions links
    text = re.sub(r"(?is)\[Discussions\]\(https://discuss\.d2l\.ai/[^)]+\).*$", "", text)
    # Normalize Jekyll/Kramdown escaped MathJax delimiters \\(...\\) and \\[...\\]
    text = re.sub(r"\\\\\((.+?)\\\\\)", r"$\1$", text, flags=re.DOTALL)
    text = re.sub(r"\\\\\[(.+?)\\\\\]", r"\n$$\n\1\n$$\n", text, flags=re.DOTALL)
    text = re.sub(r"\\\((.+?)\\\)", r"$\1$", text, flags=re.DOTALL)
    text = re.sub(r"\\\[(.+?)\\\]", r"\n$$\n\1\n$$\n", text, flags=re.DOTALL)
    # Strip D2L raw `.. math::` wrapper into $$...$$
    text = re.sub(r"(?m)^\$\$\s*$", "$$", text)

    text = normalize_text(text)

    # Extract H1 title outside fenced code blocks (so Python `# comments` are ignored)
    prose_only = re.sub(r"```[\s\S]*?```", "", text)
    h1_match = re.search(r"(?m)^#\s+(.+)$", prose_only)
    chapter = h1_match.group(1).strip() if h1_match else path.stem.replace("-", " ").title()

    return _split_markdown_by_headings(
        text,
        default_chapter=chapter,
        default_topic=item_meta.get("topic") or _infer_topic(chapter),
    )


def _split_markdown_by_headings(
    md: str,
    default_chapter: str,
    default_topic: str,
) -> list[dict[str, Any]]:
    """Split a Markdown document into sections by ## / ### headings without breaking code blocks."""
    sections: list[dict[str, Any]] = []
    cur_section = default_chapter
    buf: list[str] = []
    in_code = False

    def flush() -> None:
        content = normalize_text("\n".join(buf))
        if len(content) >= 100:
            sections.append(
                {
                    "chapter": default_chapter,
                    "section": cur_section,
                    "page_start": None,
                    "page_end": None,
                    "text": content,
                    "topic": default_topic,
                }
            )

    for line in md.splitlines():
        if line.strip().startswith("```"):
            in_code = not in_code
            buf.append(line)
            continue
        if not in_code:
            m = re.match(r"^(#{1,3})\s+(.+)$", line)
            if m:
                heading = m.group(2).strip().strip("#").strip()
                if heading.lower() in {"exercises", "summary", "discussions"} and len(buf) > 0:
                    # Keep Summary and Exercises as their own section for worked/practice awareness
                    flush()
                    buf = []
                    cur_section = heading
                    continue
                flush()
                buf = []
                cur_section = heading
                continue
        buf.append(line)

    flush()
    return sections


def _infer_topic(text: str) -> str:
    low = text.lower()
    mapping = [
        ("support vector", "svm"),
        ("svm", "svm"),
        ("kernel", "kernels"),
        ("naive bayes", "naive_bayes"),
        ("gaussian discriminant", "gda"),
        ("logistic", "logistic_regression"),
        ("linear regression", "linear_regression"),
        ("gradient descent", "gradient_descent"),
        ("perceptron", "perceptron"),
        ("regularization", "regularization"),
        ("generalization", "generalization"),
        ("bias", "bias_variance"),
        ("backprop", "backpropagation"),
        ("convolutional", "cnn"),
        ("pooling", "cnn_pooling"),
        ("dropout", "dropout"),
        ("transformer", "transformer"),
        ("attention", "attention"),
        ("word2vec", "word2vec"),
        ("glove", "glove"),
        ("bert", "bert"),
        ("rnn", "rnn_lm"),
    ]
    for needle, tag in mapping:
        if needle in low:
            return tag
    return "general"


def parse_all(subject_filter: str | None = None) -> None:
    configs = load_subject_configs(subject_filter)
    for cfg in configs:
        subject_id = cfg["subject_id"]
        out_dir = PROCESSED_DIR / subject_id
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "parsed_docs.jsonl"

        records: list[dict[str, Any]] = []
        for source in cfg.get("sources", []):
            source_id = source["source_id"]
            fmt = source["format"]
            for item in source.get("urls", []):
                raw_path = RAW_DIR / subject_id / source_id / item["name"]
                if not raw_path.exists():
                    print(f"  [WARN] Missing raw file: {raw_path}")
                    continue

                if fmt == "pdf":
                    sections = parse_pdf(raw_path, source, item)
                elif fmt == "html_mathjax":
                    sections = parse_html_mathjax(raw_path, source, item)
                elif fmt == "markdown":
                    sections = parse_markdown(raw_path, source, item)
                else:
                    raise ValueError(f"Unsupported source format: {fmt}")

                for idx, sec in enumerate(sections):
                    records.append(
                        {
                            "doc_id": f"{subject_id}__{source_id}__{raw_path.stem}__{idx:03d}",
                            "subject_id": subject_id,
                            "source_id": source_id,
                            "source_title": source["title"],
                            "source_url": item["url"],
                            "author_style": source["author_style"],
                            "language": source["language"],
                            "file_name": item["name"],
                            "chapter": sec["chapter"],
                            "section": sec["section"],
                            "page_start": sec["page_start"],
                            "page_end": sec["page_end"],
                            "topic": sec["topic"],
                            "text": sec["text"],
                        }
                    )

        with out_path.open("w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        total_chars = sum(len(r["text"]) for r in records)
        print(
            f"[{subject_id}] Parsed {len(records)} clean sections "
            f"({total_chars:,} chars) -> {out_path.relative_to(REPO_ROOT)}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse and clean raw EduTutor sources.")
    parser.add_argument("--subject", default=None, help="Optional subject_id filter.")
    args = parser.parse_args()
    parse_all(subject_filter=args.subject)


if __name__ == "__main__":
    main()
