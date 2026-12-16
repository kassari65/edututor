"""Two-Layer Answer Verification: Groundedness Check + Sandboxed Code Math Verification."""

from __future__ import annotations

import ast
import json
import logging
import re
import subprocess
import sys
from dataclasses import dataclass, field

from app.rag.query_analyzer import QueryAnalysis
from app.rag.vector_store import RetrievedChunk
from app.schemas import ChatMessage, ChatRequest
from app.services.llm_client import AIService

logger = logging.getLogger("edututor.verifier")

_ALLOWED_IMPORTS = {"math", "numpy", "sympy", "fractions", "statistics", "json"}
_FORBIDDEN_CALLS = {
    "open",
    "exec",
    "eval",
    "compile",
    "__import__",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "vars",
    "input",
    "breakpoint",
    "dir",
    "type",
}
_CITATION_RE = re.compile(r"\[S(\d+)\]")
_NUMBER_RE = re.compile(r"-?\d+(?:\.\d+)?")
_LATEX_FRAC_RE = re.compile(r"\\frac\{\s*(-?\d+(?:\.\d+)?)\s*\}\{\s*(-?\d+(?:\.\d+)?)\s*\}")
_PLAIN_FRAC_RE = re.compile(r"(?<![\w.])(-?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)(?![\w.])")


@dataclass
class VerificationResult:
    groundedness_score: float | None = None
    is_grounded: bool | None = None
    citations_valid: bool = True
    cited_indices: list[int] = field(default_factory=list)
    unsupported_claims: list[str] = field(default_factory=list)
    math_verification_ran: bool = False
    math_verified: bool | None = None
    math_code: str | None = None
    math_output: str | None = None
    math_discrepancy: str | None = None


def validate_safe_math_ast(code: str) -> tuple[bool, str]:
    """Strictly validate generated math verification Python code before sandboxed execution."""
    if len(code) > 4000:
        return False, "Code exceeds maximum allowed length (4000 chars)."
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"Syntax error: {exc}"

    nodes = list(ast.walk(tree))
    if len(nodes) > 300:
        return False, "Code AST exceeds node limit (300)."

    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root not in _ALLOWED_IMPORTS:
                    return False, f"Disallowed import: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            root = (node.module or "").split(".")[0]
            if root not in _ALLOWED_IMPORTS:
                return False, f"Disallowed import-from: {node.module}"
        elif isinstance(node, ast.Attribute):
            if node.attr.startswith("__") and node.attr.endswith("__"):
                return False, f"Disallowed dunder attribute: {node.attr}"
        elif isinstance(node, ast.Name):
            if node.id.startswith("__") or node.id in _FORBIDDEN_CALLS:
                return False, f"Disallowed identifier: {node.id}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in _FORBIDDEN_CALLS:
                return False, f"Disallowed call: {node.func.id}"

    return True, "ok"


def execute_safe_math_code(code: str, timeout_seconds: float = 8.0) -> tuple[bool, str]:
    """Execute validated math code in an isolated subprocess with empty environment & timeout."""
    ok, reason = validate_safe_math_ast(code)
    if not ok:
        return False, f"Blocked by AST sandbox: {reason}"

    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-c", code],
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            env={"PATH": ""},  # Isolate from .env / API keys
        )
    except subprocess.TimeoutExpired:
        return False, "Execution timed out."
    except Exception as exc:
        return False, f"Execution error: {exc}"

    if proc.returncode != 0:
        err = (proc.stderr or "").strip()[:400]
        return False, f"Runtime error: {err}"

    return True, (proc.stdout or "").strip()[:2000]


def _extract_python_code(raw: str) -> str:
    text = raw.strip()
    m = re.search(r"```(?:python)?\s*([\s\S]*?)```", text)
    if m:
        return m.group(1).strip()
    return text


def _extract_floats(text: str) -> list[float]:
    vals: list[float] = []
    for tok in _NUMBER_RE.findall(text):
        try:
            vals.append(float(tok))
        except ValueError:
            continue
    for num_s, den_s in _LATEX_FRAC_RE.findall(text) + _PLAIN_FRAC_RE.findall(text):
        try:
            den = float(den_s)
            if abs(den) > 1e-12:
                vals.append(float(num_s) / den)
        except ValueError:
            continue
    return vals


def _check_numeric_alignment(answer_text: str, math_stdout: str) -> tuple[bool, str | None]:
    """Check whether key computed numbers from Python appear consistently in the LLM's answer."""
    ans_nums = _extract_floats(answer_text)
    if not ans_nums:
        return False, "Câu trả lời không chứa giá trị số để đối chiếu với kết quả code."

    # Try parsing JSON dict from stdout first, otherwise extract numbers
    computed_nums: list[float] = []
    try:
        parsed = json.loads(math_stdout.splitlines()[-1])
        if isinstance(parsed, dict):
            for val in parsed.values():
                if isinstance(val, (int, float)):
                    computed_nums.append(float(val))
                elif isinstance(val, list):
                    for sub in val:
                        if isinstance(sub, (int, float)):
                            computed_nums.append(float(sub))
    except Exception:
        computed_nums = _extract_floats(math_stdout)

    if not computed_nums:
        return True, None

    missing: list[float] = []
    for target in computed_nums:
        tol = max(1e-2, abs(target) * 0.015)
        if not any(abs(a - target) <= tol for a in ans_nums):
            missing.append(target)

    if missing:
        return (
            False,
            f"Phát hiện chênh lệch số học: kết quả kiểm chứng bằng Python/NumPy = {math_stdout}, "
            f"nhưng giá trị {missing} chưa khớp trong câu trả lời.",
        )
    return True, None


async def generate_and_run_math_check(
    *,
    query: str,
    ai_service: AIService,
    math_timeout_seconds: float = 3.0,
) -> tuple[str | None, bool, str | None]:
    """Generate and run sandboxed Python math verification once (reusable across dual answers)."""
    code_prompt = (
        "Write a short, self-contained Python script using only `math`, `numpy`, `sympy`, "
        "or `json` to independently compute the exact numeric answer(s) to the problem below. "
        "The LAST line printed MUST be `print(json.dumps({...}))` with rounded floats "
        "(4 decimals) or exact integers. Output ONLY Python code, no explanation.\n\n"
        f"Problem: {query}"
    )
    try:
        code_resp = await ai_service.chat(
            ChatRequest(
                messages=[ChatMessage(role="user", content=code_prompt)],
                temperature=0.0,
                max_tokens=450,
                enable_thinking=False,
            )
        )
        code = _extract_python_code(code_resp.reply)
        ok, stdout = execute_safe_math_code(code, timeout_seconds=math_timeout_seconds)
        return code, ok, stdout
    except Exception as exc:
        logger.warning("Math verification failed cleanly: %s", exc)
        return None, False, f"Math verification unavailable: {type(exc).__name__}"


async def verify_answer(
    *,
    analysis: QueryAnalysis,
    answer: str,
    knowledge_chunks: list[RetrievedChunk],
    ai_service: AIService,
    math_timeout_seconds: float = 3.0,
    run_groundedness_llm: bool = True,
    precomputed_math: tuple[str | None, bool, str | None] | None = None,
) -> VerificationResult:
    """Run Layer A (Groundedness + Citation Check) and Layer B (Sandboxed Code Math Check)."""
    result = VerificationResult()

    # --- Layer A: Citation validity + Groundedness check ---
    cited = sorted({int(m.group(1)) for m in _CITATION_RE.finditer(answer)})
    result.cited_indices = cited
    max_idx = len(knowledge_chunks)
    result.citations_valid = all(1 <= i <= max_idx for i in cited)

    if knowledge_chunks and run_groundedness_llm:
        snippets = "\n\n".join(
            f"[S{i}] {c.content[:500]}" for i, c in enumerate(knowledge_chunks, start=1)
        )
        judge_prompt = (
            "Check whether the AI tutor answer is grounded in the retrieved context [S1..Sk]. "
            "Return ONLY valid JSON:\n"
            '{"groundedness_score": 0.0_to_1.0, "is_grounded": true_or_false, '
            '"unsupported_claims": ["short claim if any"]}\n\n'
            f"CONTEXT:\n{snippets}\n\nANSWER:\n{answer[:4000]}"
        )
        try:
            resp = await ai_service.chat(
                ChatRequest(
                    messages=[ChatMessage(role="user", content=judge_prompt)],
                    temperature=0.0,
                    max_tokens=300,
                    enable_thinking=False,
                )
            )
            m = re.search(r"\{[\s\S]*\}", resp.reply)
            if m:
                data = json.loads(m.group(0))
                score = max(0.0, min(1.0, float(data.get("groundedness_score", 0.8))))
                result.groundedness_score = round(score, 3)
                result.is_grounded = bool(data.get("is_grounded", score >= 0.7))
                claims = data.get("unsupported_claims", [])
                if isinstance(claims, list):
                    result.unsupported_claims = [str(c)[:200] for c in claims[:5] if str(c).strip()]
        except Exception as exc:
            logger.warning("Groundedness check failed cleanly: %s", exc)

    # --- Layer B: Sandboxed Python/NumPy/SymPy Math Verification ---
    if analysis.needs_math_verification:
        result.math_verification_ran = True
        if precomputed_math is not None:
            code, ok, stdout = precomputed_math
        else:
            code, ok, stdout = await generate_and_run_math_check(
                query=analysis.original_query,
                ai_service=ai_service,
                math_timeout_seconds=math_timeout_seconds,
            )
        result.math_code = code
        result.math_output = stdout
        if ok and stdout:
            aligned, discrepancy = _check_numeric_alignment(answer, stdout)
            result.math_verified = aligned
            result.math_discrepancy = discrepancy
        else:
            result.math_verified = False
            result.math_discrepancy = stdout

    return result
