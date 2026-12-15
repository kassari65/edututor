"""Embed processed knowledge chunks, persona exemplars, and MathDial moves into Qdrant + BM25.

Usage:
    uv run python -m scripts.data.index_qdrant --recreate
    uv run python -m scripts.data.index_qdrant --subject machine_learning --recreate
"""

from __future__ import annotations

import argparse
import gc
import json
import time
import uuid
from pathlib import Path
from typing import Any

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PayloadSchemaType, PointStruct, VectorParams

from app.config import Settings, get_settings
from app.rag.vector_store import PEDAGOGY_COLLECTION, tokenize_bm25
from app.services.llm_client import sort_embedding_data
from scripts.data.fetch_sources import REPO_ROOT, load_subject_configs
from scripts.data.parse_and_clean import PROCESSED_DIR

BATCH_SIZE = 16


class QuotaExhaustedError(RuntimeError):
    """Raised when upstream embedding API hits a hard free-tier/daily quota cap."""


def deterministic_uuid(key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"edututor:{key}"))


def _retry_delay_seconds(exc: Exception, attempt: int) -> float:
    response = getattr(exc, "response", None)
    if response is not None:
        retry_after = response.headers.get("retry-after")
        if retry_after:
            try:
                return max(1.0, min(65.0, float(retry_after)))
            except ValueError:
                pass
    return float(min(30, 5 * (attempt + 1)))


def _is_hard_quota_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    return (
        "free_tier" in msg
        or "perday" in msg
        or "exceeded your current quota" in msg
        or "check your plan and billing" in msg
    )


def embed_texts(
    client: OpenAI,
    model: str,
    texts: list[str],
    dimensions: int | None = None,
) -> list[list[float]]:
    vectors: list[list[float]] = []
    retryable = (RateLimitError, APITimeoutError, APIConnectionError, InternalServerError)
    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start : start + BATCH_SIZE]
        kwargs: dict[str, Any] = {"model": model, "input": batch}
        if dimensions is not None:
            kwargs["dimensions"] = dimensions
        for attempt in range(5):
            try:
                resp = client.embeddings.create(**kwargs)
                break
            except retryable as exc:
                if isinstance(exc, RateLimitError) and _is_hard_quota_error(exc) and attempt >= 1:
                    raise QuotaExhaustedError(str(exc)[:240]) from exc
                wait_s = _retry_delay_seconds(exc, attempt)
                print(
                    f"  [retry {attempt + 1}/5] {type(exc).__name__} on batch {start}; "
                    f"pausing {wait_s:.0f}s...",
                    flush=True,
                )
                time.sleep(wait_s)
        else:
            resp = client.embeddings.create(**kwargs)
        ordered = sort_embedding_data(resp.data)
        vectors.extend(list(item.embedding) for item in ordered)
    return vectors


def stream_embed_and_upsert(
    client: OpenAI,
    model: str,
    qdrant: QdrantClient,
    collection_name: str,
    texts: list[str],
    ids: list[str],
    payloads: list[dict[str, Any]],
    recreate: bool,
    dimensions: int | None = None,
    keyword_index_fields: tuple[str, ...] = (),
) -> None:
    """Embed and upsert batch-by-batch to keep peak RAM low (<200MB on 512MB Cloud plans)."""
    if not texts:
        return
    created = False
    for start in range(0, len(texts), BATCH_SIZE):
        b_texts = texts[start : start + BATCH_SIZE]
        b_ids = ids[start : start + BATCH_SIZE]
        b_payloads = payloads[start : start + BATCH_SIZE]
        b_vecs = embed_texts(client, model, b_texts, dimensions=dimensions)

        if not created:
            dim = len(b_vecs[0])
            if recreate and qdrant.collection_exists(collection_name):
                qdrant.delete_collection(collection_name)
            if not qdrant.collection_exists(collection_name):
                qdrant.create_collection(
                    collection_name=collection_name,
                    vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
                )
            for field_name in keyword_index_fields:
                try:
                    qdrant.create_payload_index(
                        collection_name=collection_name,
                        field_name=field_name,
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                except Exception:
                    pass
            created = True

        points = [
            PointStruct(id=deterministic_uuid(item_id), vector=vec, payload=payload)
            for item_id, vec, payload in zip(b_ids, b_vecs, b_payloads, strict=True)
        ]
        qdrant.upsert(collection_name=collection_name, points=points)
        del b_vecs, points
    gc.collect()


def build_bm25_file(subject_id: str, chunks: list[dict[str, Any]], qdrant_dir: Path) -> Path:
    bm25_dir = qdrant_dir / "bm25"
    bm25_dir.mkdir(parents=True, exist_ok=True)
    out_path = bm25_dir / f"{subject_id}.json"

    bm25_docs = []
    for chunk in chunks:
        heading_prefix = f"{chunk.get('chapter', '')} {chunk.get('section', '')}"
        tokens = tokenize_bm25(f"{heading_prefix}\n{chunk['content']}")
        meta = {k: v for k, v in chunk.items() if k != "content"}
        bm25_docs.append(
            {
                "chunk_id": chunk["chunk_id"],
                "tokens": tokens,
                "content": chunk["content"],
                "metadata": meta,
            }
        )
    out_path.write_text(json.dumps(bm25_docs, ensure_ascii=False), encoding="utf-8")
    return out_path


def build_lexical_collection_file(
    collection_name: str,
    rows: list[dict[str, Any]],
    qdrant_dir: Path,
) -> Path:
    """Persist lightweight lexical fallback payloads for Persona & Pedagogy collections."""
    lex_dir = qdrant_dir / "lexical"
    lex_dir.mkdir(parents=True, exist_ok=True)
    out_path = lex_dir / f"{collection_name}.json"
    out_path.write_text(json.dumps(rows, ensure_ascii=False), encoding="utf-8")
    return out_path


def run_indexing(
    subject_filter: str | None = None,
    recreate: bool = False,
    env_file: str | None = None,
) -> None:
    settings = Settings(_env_file=env_file) if env_file else get_settings()
    embed_client = OpenAI(
        base_url=settings.effective_embedding_base_url,
        api_key=settings.effective_embedding_api_key,
        timeout=120.0,
    )
    embed_model = settings.embedding_model

    qdrant_dir = (
        Path(settings.qdrant_path)
        if Path(settings.qdrant_path).is_absolute()
        else REPO_ROOT / settings.qdrant_path
    )
    qdrant_dir.mkdir(parents=True, exist_ok=True)
    if settings.qdrant_url.strip():
        api_key = settings.qdrant_api_key.get_secret_value().strip() or None
        qdrant = QdrantClient(url=settings.qdrant_url.strip(), api_key=api_key)
        print(f"Indexing into remote Qdrant: {settings.qdrant_url}")
    else:
        qdrant = QdrantClient(path=str(qdrant_dir))
        print(f"Indexing into local Qdrant: {qdrant_dir}")

    started = time.perf_counter()
    configs = load_subject_configs(subject_filter)
    ped_path = PROCESSED_DIR / "pedagogy" / "mathdial_moves.jsonl"

    # Phase A: Always build BM25 + lexical Persona/Pedagogy indices FIRST (0 API calls, <1s).
    # Guarantees complete grounded retrieval even when cloud free-tier embedding hits HTTP 429.
    for cfg in configs:
        sid = cfg["subject_id"]
        sub_dir = PROCESSED_DIR / sid
        ex_col = cfg["collections"]["persona"]
        kb_rows = [
            json.loads(line)
            for line in (sub_dir / "knowledge_chunks.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        ex_rows = [
            json.loads(line)
            for line in (sub_dir / "persona_exemplars.jsonl")
            .read_text(encoding="utf-8")
            .splitlines()
            if line.strip()
        ]
        bm25_path = build_bm25_file(sid, kb_rows, qdrant_dir)
        build_lexical_collection_file(ex_col, ex_rows, qdrant_dir)
        print(
            f"[{sid}] Built BM25 ({len(kb_rows)} chunks -> {bm25_path.name}) "
            f"+ lexical persona ({len(ex_rows)} exemplars)",
            flush=True,
        )
        del kb_rows, ex_rows
    if subject_filter is None and ped_path.exists():
        ped_rows = [
            json.loads(line)
            for line in ped_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        build_lexical_collection_file(PEDAGOGY_COLLECTION, ped_rows, qdrant_dir)
        print(f"[pedagogy] Built lexical MathDial store ({len(ped_rows)} moves)", flush=True)
        del ped_rows
    gc.collect()

    # Phase B: Best-effort dense embedding into Qdrant (degrades cleanly to BM25 on 429 quota).
    dense_mode = "hybrid_dense_bm25"
    try:
        for cfg in configs:
            sid = cfg["subject_id"]
            sub_dir = PROCESSED_DIR / sid
            kb_col = cfg["collections"]["knowledge"]
            ex_col = cfg["collections"]["persona"]

            kb_rows = [
                json.loads(line)
                for line in (sub_dir / "knowledge_chunks.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]
            ex_rows = [
                json.loads(line)
                for line in (sub_dir / "persona_exemplars.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if line.strip()
            ]

            t0 = time.perf_counter()
            kb_texts = [
                f"{r.get('chapter', '')} - {r.get('section', '')}\n{r['content']}" for r in kb_rows
            ]
            stream_embed_and_upsert(
                embed_client,
                embed_model,
                qdrant,
                kb_col,
                kb_texts,
                [r["chunk_id"] for r in kb_rows],
                kb_rows,
                recreate=recreate,
                dimensions=settings.embedding_dimensions,
                keyword_index_fields=("topic_tags", "source_id"),
            )
            del kb_texts
            gc.collect()

            ex_texts = [
                f"[{r['intent']}] {' '.join(r.get('topic_tags', []))}\n{r['content']}"
                for r in ex_rows
            ]
            stream_embed_and_upsert(
                embed_client,
                embed_model,
                qdrant,
                ex_col,
                ex_texts,
                [r["exemplar_id"] for r in ex_rows],
                ex_rows,
                recreate=recreate,
                dimensions=settings.embedding_dimensions,
                keyword_index_fields=("persona_id", "intent", "topic_tags"),
            )
            elapsed = time.perf_counter() - t0
            print(
                f"[{sid}] Dense-indexed {len(kb_rows)} knowledge ({kb_col}) + "
                f"{len(ex_rows)} persona ({ex_col}) in {elapsed:.1f}s",
                flush=True,
            )
            del kb_rows, ex_rows, ex_texts
            gc.collect()

        # Index shared MathDial pedagogy moves
        if subject_filter is None and ped_path.exists():
            t0 = time.perf_counter()
            ped_rows = [
                json.loads(line)
                for line in ped_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            ped_texts = [
                f"Move: {r['move_type']}\nConfusion: {r.get('student_confusion', '')}\n"
                f"Student: {r.get('student_utterance', '')}\nTeacher: {r['teacher_response']}"
                for r in ped_rows
            ]
            stream_embed_and_upsert(
                embed_client,
                embed_model,
                qdrant,
                PEDAGOGY_COLLECTION,
                ped_texts,
                [r["move_id"] for r in ped_rows],
                ped_rows,
                recreate=recreate,
                dimensions=settings.embedding_dimensions,
                keyword_index_fields=("move_type",),
            )
            print(
                f"[pedagogy] Dense-indexed {len(ped_rows)} MathDial moves ({PEDAGOGY_COLLECTION}) "
                f"in {time.perf_counter() - t0:.1f}s",
                flush=True,
            )
            del ped_rows, ped_texts
            gc.collect()
    except (QuotaExhaustedError, RateLimitError, APIStatusError) as exc:
        dense_mode = "bm25_lexical_fallback"
        print(
            f"[index_qdrant] Upstream embedding quota/limit reached ({type(exc).__name__}); "
            "all BM25 knowledge + lexical Persona/Pedagogy indices are ready — continuing cleanly.",
            flush=True,
        )
    finally:
        qdrant.close()

    marker = qdrant_dir / "bootstrap_ready.json"
    marker.write_text(
        json.dumps(
            {
                "mode": dense_mode,
                "subjects": [cfg["subject_id"] for cfg in configs],
                "elapsed_seconds": round(time.perf_counter() - started, 1),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nAll indexing completed ({dense_mode}) in {time.perf_counter() - started:.1f}s.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Embed and index EduTutor data into Qdrant+BM25.")
    parser.add_argument("--subject", default=None, help="Optional subject_id filter.")
    parser.add_argument("--recreate", action="store_true", help="Drop and recreate collections.")
    parser.add_argument(
        "--env-file", default=None, help="Optional .env file (e.g. .env.production)."
    )
    args = parser.parse_args()
    run_indexing(subject_filter=args.subject, recreate=args.recreate, env_file=args.env_file)


if __name__ == "__main__":
    main()
