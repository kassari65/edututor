"""Lightweight in-memory LLM & RAG runtime observability store.

Tracks per-request stage latencies, token throughput, groundedness, citation validity,
math verification outcomes, and error rates with bounded memory (~500 events max).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any


def compute_percentiles(values: list[float]) -> dict[str, float]:
    """Compute P50, P90, P95, P99 using linear interpolation."""
    if not values:
        return {"p50": 0.0, "p90": 0.0, "p95": 0.0, "p99": 0.0}
    ordered = sorted(values)
    n = len(ordered)

    def pct(p: float) -> float:
        if n == 1:
            return round(ordered[0], 2)
        idx = (p / 100.0) * (n - 1)
        lo = int(idx)
        hi = min(lo + 1, n - 1)
        frac = idx - lo
        return round(ordered[lo] + frac * (ordered[hi] - ordered[lo]), 2)

    return {
        "p50": pct(50),
        "p90": pct(90),
        "p95": pct(95),
        "p99": pct(99),
    }


@dataclass
class RequestTelemetryEvent:
    timestamp: str
    endpoint: str
    subject_id: str
    persona_id: str
    pipeline_mode: str
    intent: str
    status: str  # "ok" | "error"
    total_ms: float
    query_analysis_ms: float = 0.0
    retrieval_ms: float = 0.0
    generation_ms: float = 0.0
    verification_ms: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    tokens_per_sec: float | None = None
    groundedness_score: float | None = None
    citations_count: int = 0
    citations_valid: bool | None = None
    math_verified: bool | None = None
    error_detail: str | None = None


class TelemetryStore:
    """Bounded ring buffer recording live tutor pipeline executions."""

    def __init__(self, max_events: int = 500) -> None:
        self._events: deque[RequestTelemetryEvent] = deque(maxlen=max_events)
        self._started_at = datetime.now(UTC).isoformat()

    def record(
        self,
        *,
        endpoint: str,
        subject_id: str,
        persona_id: str,
        pipeline_mode: str,
        intent: str,
        status: str,
        total_ms: float,
        query_analysis_ms: float = 0.0,
        retrieval_ms: float = 0.0,
        generation_ms: float = 0.0,
        verification_ms: float = 0.0,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        groundedness_score: float | None = None,
        citations_count: int = 0,
        citations_valid: bool | None = None,
        math_verified: bool | None = None,
        error_detail: str | None = None,
    ) -> None:
        tps: float | None = None
        if completion_tokens > 0 and generation_ms > 0:
            tps = round(completion_tokens / (generation_ms / 1000.0), 2)

        self._events.append(
            RequestTelemetryEvent(
                timestamp=datetime.now(UTC).isoformat(),
                endpoint=endpoint,
                subject_id=subject_id,
                persona_id=persona_id,
                pipeline_mode=pipeline_mode,
                intent=intent,
                status=status,
                total_ms=round(total_ms, 2),
                query_analysis_ms=round(query_analysis_ms, 2),
                retrieval_ms=round(retrieval_ms, 2),
                generation_ms=round(generation_ms, 2),
                verification_ms=round(verification_ms, 2),
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                tokens_per_sec=tps,
                groundedness_score=groundedness_score,
                citations_count=citations_count,
                citations_valid=citations_valid,
                math_verified=math_verified,
                error_detail=error_detail[:180] if error_detail else None,
            )
        )

    def snapshot(self, recent_limit: int = 12) -> dict[str, Any]:
        events = list(self._events)
        total = len(events)
        ok_events = [e for e in events if e.status == "ok"]
        err_count = total - len(ok_events)

        totals_ms = [e.total_ms for e in ok_events]
        ret_ms = [e.retrieval_ms for e in ok_events if e.retrieval_ms > 0]
        gen_ms = [e.generation_ms for e in ok_events if e.generation_ms > 0]
        tps_vals = [e.tokens_per_sec for e in ok_events if e.tokens_per_sec is not None]
        g_scores = [e.groundedness_score for e in ok_events if e.groundedness_score is not None]
        cite_checks = [e.citations_valid for e in ok_events if e.citations_valid is not None]
        math_checks = [e.math_verified for e in ok_events if e.math_verified is not None]

        def avg(vals: list[float]) -> float | None:
            return round(sum(vals) / len(vals), 2) if vals else None

        return {
            "started_at": self._started_at,
            "total_requests": total,
            "ok_requests": len(ok_events),
            "error_requests": err_count,
            "error_rate": round(err_count / total, 4) if total else 0.0,
            "avg_total_ms": avg(totals_ms),
            "avg_retrieval_ms": avg(ret_ms),
            "avg_generation_ms": avg(gen_ms),
            "avg_tokens_per_sec": avg(tps_vals),
            "latency_percentiles_ms": compute_percentiles(totals_ms),
            "avg_groundedness": round(sum(g_scores) / len(g_scores), 3) if g_scores else None,
            "citation_validity_rate": (
                round(sum(1 for x in cite_checks if x) / len(cite_checks), 3)
                if cite_checks
                else None
            ),
            "math_pass_rate": (
                round(sum(1 for x in math_checks if x) / len(math_checks), 3)
                if math_checks
                else None
            ),
            "recent_events": [asdict(e) for e in reversed(events[-recent_limit:])],
        }
