"""Evaluation benchmark & live observability endpoints (/api/v1/eval/summary)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Request, Response

from app.config import get_settings
from app.rate_limit import limiter
from app.security import verify_api_key
from app.services.telemetry import TelemetryStore

REPO_ROOT = Path(__file__).resolve().parents[2]
EVAL_DIR = REPO_ROOT / "data" / "eval"
LATEST_BENCHMARK_PATH = EVAL_DIR / "results" / "latest_benchmark.json"

router = APIRouter(
    prefix="/api/v1/eval",
    tags=["Evaluation & Observability"],
    dependencies=[Depends(verify_api_key)],
)


def _default_limit() -> str:
    return get_settings().rate_limit_default


def _load_dataset_summary() -> dict[str, Any]:
    subjects: dict[str, int] = {}
    intents: dict[str, int] = {}
    total = 0
    numeric_verified = 0

    if EVAL_DIR.exists():
        for path in sorted(EVAL_DIR.glob("*_eval.jsonl")):
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            total += len(rows)
            for row in rows:
                sid = str(row.get("subject_id", path.stem))
                subjects[sid] = subjects.get(sid, 0) + 1
                intent = str(row.get("intent", "unknown"))
                intents[intent] = intents.get(intent, 0) + 1
                if row.get("verify_with_code") or row.get("expected_numeric"):
                    numeric_verified += 1

    rubric_criteria: list[str] = []
    rubric_path = EVAL_DIR / "rubric.json"
    if rubric_path.exists():
        rubric = json.loads(rubric_path.read_text(encoding="utf-8"))
        rubric_criteria = list(rubric.get("criteria", {}).keys())

    return {
        "total_questions": total,
        "numeric_ground_truth_questions": numeric_verified,
        "by_subject": subjects,
        "by_intent": intents,
        "rubric_criteria": rubric_criteria,
    }


def _load_latest_benchmark() -> dict[str, Any] | None:
    if not LATEST_BENCHMARK_PATH.exists():
        return None
    try:
        return json.loads(LATEST_BENCHMARK_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


@router.get("/summary")
@limiter.limit(_default_limit)
async def get_evaluation_summary(request: Request, response: Response) -> dict[str, Any]:
    """Return latest persisted M1-M5 benchmark results plus live server telemetry."""
    telemetry: TelemetryStore | None = getattr(request.app.state, "telemetry", None)
    live = telemetry.snapshot() if telemetry is not None else TelemetryStore().snapshot()
    return {
        "dataset_summary": _load_dataset_summary(),
        "benchmark": _load_latest_benchmark(),
        "live_telemetry": live,
    }
