"""Dual-Retrieval vector & lexical store (Qdrant local/remote + BM25 per subject)."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue
from rank_bm25 import BM25Okapi

from app.config import Settings

logger = logging.getLogger("edututor.vector_store")

PEDAGOGY_COLLECTION = "edututor_pedagogy_mathdial"

_TOKEN_RE = re.compile(r"[a-zA-Z0-9_]+")
_STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "was", "were",
    "be", "been", "for", "on", "with", "as", "by", "at", "that", "this", "it",
    "from", "we", "you", "can", "will", "not", "if", "then", "have", "has",
}


def tokenize_bm25(text: str) -> list[str]:
    """Lightweight technical-term-preserving tokenizer for English/formula BM25."""
    tokens = [m.group(0).lower() for m in _TOKEN_RE.finditer(text)]
    return [t for t in tokens if len(t) > 1 and t not in _STOPWORDS]


@dataclass
class RetrievedChunk:
    item_id: str
    content: str
    score: float
    channel: str  # "dense" | "bm25" | "hybrid" | "persona" | "pedagogy"
    metadata: dict[str, Any] = field(default_factory=dict)


class _BM25SubjectIndex:
    def __init__(self, docs: list[dict[str, Any]]) -> None:
        self.docs = docs
        corpus = [doc["tokens"] for doc in docs]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    def search(self, query: str, top_k: int = 12) -> list[RetrievedChunk]:
        if not self.bm25 or not self.docs:
            return []
        q_tokens = tokenize_bm25(query)
        if not q_tokens:
            return []
        scores = self.bm25.get_scores(q_tokens)
        ranked_indices = sorted(range(len(scores)), key=lambda i: float(scores[i]), reverse=True)
        results: list[RetrievedChunk] = []
        for idx in ranked_indices[:top_k]:
            sc = float(scores[idx])
            if sc <= 0.0:
                break
            doc = self.docs[idx]
            meta = dict(doc["metadata"])
            meta["bm25_score"] = round(sc, 4)
            results.append(
                RetrievedChunk(
                    item_id=doc["chunk_id"],
                    content=doc["content"],
                    score=sc,
                    channel="bm25",
                    metadata=meta,
                )
            )
        return results


class DualVectorStore:
    """Manages per-subject Knowledge (BM25 + Qdrant), Persona (Qdrant), and Pedagogy stores."""

    def __init__(
        self,
        settings: Settings,
        repo_root: Path,
        subject_collections: dict[str, str] | None = None,
    ) -> None:
        self._settings = settings
        self._repo_root = repo_root
        self._qdrant_dir = (
            Path(settings.qdrant_path)
            if Path(settings.qdrant_path).is_absolute()
            else repo_root / settings.qdrant_path
        )
        self._client: QdrantClient | None = None
        self._bm25_indices: dict[str, _BM25SubjectIndex] = {}
        self._lexical_collections: dict[str, list[dict[str, Any]]] = {}
        self._collection_to_subject: dict[str, str] = {
            col: sid for sid, col in (subject_collections or {}).items()
        }

        if settings.qdrant_url.strip():
            api_key = settings.qdrant_api_key.get_secret_value().strip() or None
            self._client = QdrantClient(url=settings.qdrant_url.strip(), api_key=api_key)
            logger.info("Connected to remote Qdrant at %s", settings.qdrant_url)
        elif self._qdrant_dir.exists():
            self._client = QdrantClient(path=str(self._qdrant_dir))
            logger.info("Opened embedded local Qdrant at %s", self._qdrant_dir)
        else:
            logger.warning(
                "Qdrant directory %s not found; run `scripts.data.index_qdrant` first.",
                self._qdrant_dir,
            )

        self._load_bm25_indices(subject_collections or {})
        self._load_lexical_collections()

    def _load_bm25_indices(self, subject_collections: dict[str, str]) -> None:
        bm25_dir = self._qdrant_dir / "bm25"
        if bm25_dir.exists():
            for path in sorted(bm25_dir.glob("*.json")):
                subject_id = path.stem
                docs = json.loads(path.read_text(encoding="utf-8"))
                self._bm25_indices[subject_id] = _BM25SubjectIndex(docs)
                logger.info("Loaded BM25 index for %s (%d chunks)", subject_id, len(docs))

        # On Cloud (remote Qdrant without disk bm25/*.json), auto-build BM25 from Qdrant payloads
        if self._client is None:
            return
        for subject_id, col_name in subject_collections.items():
            if subject_id in self._bm25_indices:
                continue
            try:
                if not self._client.collection_exists(col_name):
                    continue
                docs: list[dict[str, Any]] = []
                offset = None
                while True:
                    points, offset = self._client.scroll(
                        collection_name=col_name,
                        limit=256,
                        offset=offset,
                        with_payload=True,
                        with_vectors=False,
                    )
                    for pt in points:
                        payload = dict(pt.payload or {})
                        content = str(payload.pop("content", ""))
                        if not content:
                            continue
                        heading = f"{payload.get('chapter', '')} {payload.get('section', '')}"
                        docs.append(
                            {
                                "chunk_id": str(payload.get("chunk_id", pt.id)),
                                "tokens": tokenize_bm25(f"{heading}\n{content}"),
                                "content": content,
                                "metadata": payload,
                            }
                        )
                    if offset is None:
                        break
                if docs:
                    self._bm25_indices[subject_id] = _BM25SubjectIndex(docs)
                    logger.info(
                        "Auto-built in-memory BM25 index for %s from Qdrant (%d chunks)",
                        subject_id,
                        len(docs),
                    )
            except Exception as exc:
                logger.warning("Could not auto-build BM25 for %s: %s", subject_id, exc)

    def _load_lexical_collections(self) -> None:
        lex_dir = self._qdrant_dir / "lexical"
        if not lex_dir.exists():
            return
        for path in sorted(lex_dir.glob("*.json")):
            col_name = path.stem
            try:
                rows = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(rows, list):
                    self._lexical_collections[col_name] = rows
                    logger.info(
                        "Loaded lexical fallback store for %s (%d items)",
                        col_name,
                        len(rows),
                    )
            except Exception as exc:
                logger.warning("Could not load lexical store %s: %s", path.name, exc)

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    @property
    def is_ready(self) -> bool:
        return self._client is not None or bool(self._bm25_indices)

    def collection_count(self, collection_name: str) -> int:
        if self._client is not None:
            try:
                if self._client.collection_exists(collection_name):
                    cnt = int(self._client.count(collection_name=collection_name, exact=True).count)
                    if cnt > 0:
                        return cnt
            except Exception:
                pass
        sid = self._collection_to_subject.get(collection_name)
        if sid and sid in self._bm25_indices:
            return len(self._bm25_indices[sid].docs)
        if collection_name in self._lexical_collections:
            return len(self._lexical_collections[collection_name])
        return 0

    def search_knowledge_dense(
        self,
        collection_name: str,
        query_vector: list[float] | None,
        top_k: int = 16,
        topic_filter: str | None = None,
    ) -> list[RetrievedChunk]:
        if (
            not query_vector
            or self._client is None
            or not self._client.collection_exists(collection_name)
        ):
            return []

        q_filter = None
        if topic_filter:
            q_filter = Filter(
                must=[FieldCondition(key="topic_tags", match=MatchValue(value=topic_filter))]
            )

        try:
            response = self._client.query_points(
                collection_name=collection_name,
                query=query_vector,
                query_filter=q_filter,
                limit=top_k,
                with_payload=True,
            )
        except Exception as exc:
            logger.warning(
                "Dense search failed on %s (%s); falling back to BM25.",
                collection_name,
                exc,
            )
            return []
        results: list[RetrievedChunk] = []
        for pt in response.points:
            payload = dict(pt.payload or {})
            content = str(payload.pop("content", ""))
            chunk_id = str(payload.get("chunk_id", pt.id))
            payload["dense_score"] = round(float(pt.score), 4)
            results.append(
                RetrievedChunk(
                    item_id=chunk_id,
                    content=content,
                    score=float(pt.score),
                    channel="dense",
                    metadata=payload,
                )
            )
        return results

    def search_knowledge_bm25(
        self,
        subject_id: str,
        query_text: str,
        top_k: int = 16,
    ) -> list[RetrievedChunk]:
        index = self._bm25_indices.get(subject_id)
        if index is None:
            return []
        return index.search(query_text, top_k=top_k)

    def search_persona_exemplars(
        self,
        collection_name: str,
        query_vector: list[float] | None,
        persona_id: str,
        top_k: int = 10,
        preferred_intents: list[str] | None = None,
        query_text: str = "",
    ) -> list[RetrievedChunk]:
        """Metadata-filtered persona exemplar retrieval (dense with lexical fallback)."""
        must_conditions = [FieldCondition(key="persona_id", match=MatchValue(value=persona_id))]
        if (
            query_vector
            and self._client is not None
            and self._client.collection_exists(collection_name)
        ):
            try:
                if preferred_intents:
                    filtered = self._query_persona_points(
                        collection_name,
                        query_vector,
                        Filter(
                            must=[
                                *must_conditions,
                                FieldCondition(
                                    key="intent", match=MatchAny(any=preferred_intents)
                                ),
                            ]
                        ),
                        top_k,
                    )
                    if len(filtered) >= min(3, top_k):
                        return filtered

                return self._query_persona_points(
                    collection_name,
                    query_vector,
                    Filter(must=must_conditions),
                    top_k,
                )
            except Exception as exc:
                logger.warning("Dense persona search failed (%s); using lexical fallback.", exc)

        # Lexical payload fallback (disk lexical JSON or Qdrant scroll) when dense is unavailable
        q_tokens = set(tokenize_bm25(query_text))
        raw_rows: list[dict[str, Any]] = []
        if collection_name in self._lexical_collections:
            raw_rows = [
                dict(r)
                for r in self._lexical_collections[collection_name]
                if r.get("persona_id") == persona_id
            ]
        elif self._client is not None and self._client.collection_exists(collection_name):
            points, _ = self._client.scroll(
                collection_name=collection_name,
                scroll_filter=Filter(must=must_conditions),
                limit=120,
                with_payload=True,
                with_vectors=False,
            )
            raw_rows = [dict(pt.payload or {}) for pt in points]

        scored: list[RetrievedChunk] = []
        for idx, payload in enumerate(raw_rows):
            content = str(payload.pop("content", ""))
            if not content:
                continue
            doc_tokens = set(tokenize_bm25(content))
            overlap = len(q_tokens & doc_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
            style_bonus = float(payload.get("style_score", 0.0)) / 40.0
            scored.append(
                RetrievedChunk(
                    item_id=str(payload.get("exemplar_id", f"ex_{idx}")),
                    content=content,
                    score=round(0.2 + overlap + style_bonus, 4),
                    channel="persona",
                    metadata=payload,
                )
            )
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]

    def _query_persona_points(
        self,
        collection_name: str,
        query_vector: list[float],
        q_filter: Filter,
        top_k: int,
    ) -> list[RetrievedChunk]:
        response = self._client.query_points(
            collection_name=collection_name,
            query=query_vector,
            query_filter=q_filter,
            limit=top_k,
            with_payload=True,
        )
        results: list[RetrievedChunk] = []
        for pt in response.points:
            payload = dict(pt.payload or {})
            content = str(payload.pop("content", ""))
            exemplar_id = str(payload.get("exemplar_id", pt.id))
            results.append(
                RetrievedChunk(
                    item_id=exemplar_id,
                    content=content,
                    score=float(pt.score),
                    channel="persona",
                    metadata=payload,
                )
            )
        return results

    def search_pedagogy_moves(
        self,
        query_vector: list[float] | None,
        move_types: list[str],
        top_k: int = 2,
        query_text: str = "",
    ) -> list[RetrievedChunk]:
        """Retrieve real MathDial teacher tutoring turns filtered by pedagogical move type."""
        q_filter = Filter(
            must=[FieldCondition(key="move_type", match=MatchAny(any=move_types))]
        )
        if (
            query_vector
            and self._client is not None
            and self._client.collection_exists(PEDAGOGY_COLLECTION)
        ):
            try:
                response = self._client.query_points(
                    collection_name=PEDAGOGY_COLLECTION,
                    query=query_vector,
                    query_filter=q_filter,
                    limit=top_k,
                    with_payload=True,
                )
                results: list[RetrievedChunk] = []
                for pt in response.points:
                    payload = dict(pt.payload or {})
                    content = str(payload.get("teacher_response", ""))
                    results.append(
                        RetrievedChunk(
                            item_id=str(payload.get("move_id", pt.id)),
                            content=content,
                            score=float(pt.score),
                            channel="pedagogy",
                            metadata=payload,
                        )
                    )
                return results
            except Exception as exc:
                logger.warning("Dense pedagogy search failed (%s); using lexical fallback.", exc)

        q_tokens = set(tokenize_bm25(query_text))
        move_set = set(move_types)
        raw_rows: list[dict[str, Any]] = []
        if PEDAGOGY_COLLECTION in self._lexical_collections:
            raw_rows = [
                dict(r)
                for r in self._lexical_collections[PEDAGOGY_COLLECTION]
                if r.get("move_type") in move_set
            ]
        elif self._client is not None and self._client.collection_exists(PEDAGOGY_COLLECTION):
            points, _ = self._client.scroll(
                collection_name=PEDAGOGY_COLLECTION,
                scroll_filter=q_filter,
                limit=80,
                with_payload=True,
                with_vectors=False,
            )
            raw_rows = [dict(pt.payload or {}) for pt in points]

        scored: list[RetrievedChunk] = []
        for idx, payload in enumerate(raw_rows):
            content = str(payload.get("teacher_response", ""))
            confusion = payload.get("student_confusion", "")
            utterance = payload.get("student_utterance", "")
            doc_tokens = set(tokenize_bm25(f"{confusion} {utterance} {content}"))
            overlap = len(q_tokens & doc_tokens) / max(1, len(q_tokens)) if q_tokens else 0.0
            scored.append(
                RetrievedChunk(
                    item_id=str(payload.get("move_id", f"md_{idx}")),
                    content=content,
                    score=round(0.2 + overlap, 4),
                    channel="pedagogy",
                    metadata=payload,
                )
            )
        scored.sort(key=lambda c: c.score, reverse=True)
        return scored[:top_k]
