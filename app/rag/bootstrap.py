"""Background cloud self-bootstrapper for embedded Qdrant + BM25 (zero external DB required).

When `AUTO_BOOTSTRAP_DATA=true` and no `QDRANT_URL` is configured (e.g. Render Free / HF Spaces),
downloads the public course materials, parses/chunks them, embeds via the configured API
(e.g. `gemini-embedding-001`), and atomically activates the local embedded Qdrant store without
blocking `/health` or requiring raw copyrighted PDFs in Git.
"""

from __future__ import annotations

import asyncio
import logging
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

    logger.info("[bootstrap 1/4] Fetching public course materials...")
    fetch_all(subject_filter=None, force=False)

    logger.info("[bootstrap 2/4] Parsing and cleaning PDF / HTML / Markdown...")
    parse_all(subject_filter=None)

    logger.info("[bootstrap 3/4] Building knowledge chunks, persona exemplars & MathDial moves...")
    for cfg in load_subject_configs():
        build_subject_datasets(cfg, max_exemplars_per_persona=60)
    build_mathdial_pedagogy(max_per_move=120)

    logger.info("[bootstrap 4/4] Embedding & indexing into local embedded Qdrant + BM25...")
    run_indexing(subject_filter=None, recreate=True)
    logger.info("[bootstrap] Completed successfully!")


async def run_cloud_bootstrap(
    app: FastAPI,
    settings: Settings,
    registry: SubjectRegistry,
    repo_root: Path,
) -> None:
    """Execute one-time data bootstrap in a worker thread and hot-swap VectorStore on completion."""
    status = BootstrapStatus(state="running", stage="fetching_and_indexing")
    app.state.bootstrap_status = status
    try:
        await asyncio.to_thread(_run_bootstrap_sync)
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
