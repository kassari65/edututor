"""Background cloud self-bootstrapper for embedded Qdrant + BM25 (zero external DB required).

Runs fetch -> parse -> build -> index in a short-lived child subprocess after Uvicorn is live so:
1. `/health` and the web UI respond immediately (<3s on Render Free 0.1 vCPU).
2. Heavy native libraries (PyMuPDF, BeautifulSoup) are 100% released back to the OS when the
   child exits, keeping steady-state FastAPI RAM well below Render's 512 MiB limit.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from fastapi import FastAPI

from app.config import Settings
from app.rag.registry import SubjectRegistry
from app.rag.vector_store import DualVectorStore

logger = logging.getLogger("edututor.bootstrap")


@dataclass
class BootstrapStatus:
    state: str = "ready"  # "ready" | "running" | "failed"
    stage: str = "done"
    error: str | None = None


def _run_bootstrap_sync() -> None:
    from scripts.data.build_datasets import build_mathdial_pedagogy, build_subject_datasets
    from scripts.data.fetch_sources import fetch_all, load_subject_configs
    from scripts.data.index_qdrant import run_indexing
    from scripts.data.parse_and_clean import parse_all

    print("[bootstrap 1/4] Fetching public course materials (cloud mode)...", flush=True)
    # Skip 7.2MB mathdial_train.jsonl on 512MB cloud plans; mathdial_test.jsonl has 400+ moves.
    fetch_all(subject_filter=None, force=False, skip_files={"mathdial_train.jsonl"})
    gc.collect()

    print("[bootstrap 2/4] Parsing and cleaning PDF / HTML / Markdown...", flush=True)
    parse_all(subject_filter=None)
    gc.collect()

    print("[bootstrap 3/4] Building knowledge chunks, persona exemplars & MathDial...", flush=True)
    for cfg in load_subject_configs():
        build_subject_datasets(cfg, max_exemplars_per_persona=50)
    build_mathdial_pedagogy(max_per_move=60)
    gc.collect()

    print("[bootstrap 4/4] Embedding & indexing into local embedded Qdrant + BM25...", flush=True)
    run_indexing(subject_filter=None, recreate=True)
    gc.collect()
    print("[bootstrap] Completed successfully!", flush=True)


async def run_cloud_bootstrap(
    app: FastAPI,
    settings: Settings,
    registry: SubjectRegistry,
    repo_root: Path,
) -> None:
    """Execute one-time data bootstrap in an isolated subprocess and hot-swap VectorStore."""
    status = BootstrapStatus(state="running", stage="waiting_for_startup")
    app.state.bootstrap_status = status
    # Let Uvicorn bind $PORT and pass Render's /health probe before starting child process.
    await asyncio.sleep(6.0)
    status.stage = "fetching_and_indexing"
    try:
        proc = await asyncio.create_subprocess_exec(
            sys.executable,
            "-m",
            "app.rag.bootstrap",
            cwd=str(repo_root),
        )
        rc = await proc.wait()
        if rc != 0:
            raise RuntimeError(f"Bootstrap subprocess exited with code {rc}")

        subject_collections = {
            sub.subject_id: sub.knowledge_collection for sub in registry.list_subjects()
        }
        new_store = DualVectorStore(
            settings=settings,
            repo_root=repo_root,
            subject_collections=subject_collections,
        )
        old_store = getattr(app.state, "vector_store", None)
        app.state.vector_store = new_store
        app.state.tutor_pipeline.store = new_store
        if old_store is not None and old_store is not new_store:
            old_store.close()
        status.state = "ready"
        status.stage = "done"
        logger.info("Hot-swapped freshly indexed embedded Qdrant into live TutorPipeline.")
    except Exception as exc:
        logger.exception("Cloud auto-bootstrap failed: %s", exc)
        status.state = "failed"
        status.stage = "error"
        status.error = str(exc)[:300]


if __name__ == "__main__":
    _run_bootstrap_sync()
