"""Local embedded Qdrant vector store (`medibrief_kb_v1`, 768-dim Cosine, zero remote calls)."""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from medibrief.kb.schemas import KBChunk
from medibrief.retrieve.embeddings import MEDCPT_EMBEDDING_DIM
from medibrief.retrieve.schemas import LocalRetrievalPrivacyError

DEFAULT_COLLECTION_NAME = "medibrief_kb_v1"
_CHUNK_NAMESPACE = uuid.UUID("a2d5e870-8d9d-4c8d-b9f1-7f4e95f3c812")


def chunk_id_to_point_id(chunk_id: str) -> str:
    """Derive a stable deterministic UUID5 Qdrant point ID from a KBChunk.chunk_id."""
    return str(uuid.uuid5(_CHUNK_NAMESPACE, chunk_id))


class LocalQdrantStore:
    """Strict local-only Qdrant embedded vector store (in-memory or D-drive filesystem).

    Enforces privacy boundary: refuses remote http:// or https:// Qdrant URLs so patient
    concept queries never leave the local machine.
    """

    def __init__(
        self,
        *,
        path: Path | str | None = None,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        vector_size: int = MEDCPT_EMBEDDING_DIM,
    ) -> None:
        if isinstance(path, str):
            lowered = path.strip().lower()
            if lowered.startswith(("http://", "https://", "grpc://")):
                raise LocalRetrievalPrivacyError(
                    f"Remote Qdrant URL '{path}' is prohibited. Medibrief AI enforces strictly "
                    "local Qdrant mode (filesystem path or ':memory:') for all RAG queries."
                )

        self._collection_name = collection_name
        self._vector_size = vector_size

        if path is None or str(path) == ":memory:":
            self._client = QdrantClient(location=":memory:")
        else:
            local_dir = Path(path)
            local_dir.mkdir(parents=True, exist_ok=True)
            self._client = QdrantClient(path=str(local_dir))

    @property
    def collection_name(self) -> str:
        return self._collection_name

    def ensure_collection(self, *, recreate: bool = False) -> None:
        """Create (or recreate) the local Cosine collection."""
        exists = self._client.collection_exists(self._collection_name)
        if exists and recreate:
            self._client.delete_collection(self._collection_name)
            exists = False
        if not exists:
            self._client.create_collection(
                collection_name=self._collection_name,
                vectors_config=VectorParams(
                    size=self._vector_size,
                    distance=Distance.COSINE,
                ),
            )

    def upsert_chunks(
        self,
        chunks: list[KBChunk],
        vectors: list[list[float]],
        *,
        recreate: bool = False,
        batch_size: int = 128,
    ) -> int:
        """Upsert KBChunks and their local MedCPT vectors into Qdrant Local."""
        if len(chunks) != len(vectors):
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match vector count ({len(vectors)})."
            )
        self.ensure_collection(recreate=recreate)
        if not chunks:
            return 0

        for start in range(0, len(chunks), batch_size):
            batch_chunks = chunks[start : start + batch_size]
            batch_vecs = vectors[start : start + batch_size]
            points = [
                PointStruct(
                    id=chunk_id_to_point_id(chunk.chunk_id),
                    vector=vec,
                    payload=chunk.model_dump(mode="json"),
                )
                for chunk, vec in zip(batch_chunks, batch_vecs, strict=True)
            ]
            self._client.upsert(collection_name=self._collection_name, points=points)
        return len(chunks)

    def count(self) -> int:
        """Return total indexed chunks in the local collection."""
        if not self._client.collection_exists(self._collection_name):
            return 0
        return int(self._client.count(collection_name=self._collection_name, exact=True).count)

    def dense_search(
        self,
        query_vector: list[float],
        *,
        top_k: int = 20,
    ) -> list[tuple[KBChunk, float]]:
        """Run local Cosine similarity search using QdrantClient.query_points()."""
        if not self._client.collection_exists(self._collection_name):
            return []
        response = self._client.query_points(
            collection_name=self._collection_name,
            query=query_vector,
            limit=top_k,
            with_payload=True,
        )
        hits: list[tuple[KBChunk, float]] = []
        for pt in response.points:
            if not pt.payload:
                continue
            chunk = KBChunk.model_validate(pt.payload)
            hits.append((chunk, round(float(pt.score), 6)))
        return hits

    def lookup_by_metadata(
        self,
        *,
        loinc_code: str | None = None,
        umls_cui: str | None = None,
        limit: int = 10,
    ) -> list[KBChunk]:
        """Exact metadata lookup by LOINC code or UMLS CUI in Qdrant Local."""
        if not self._client.collection_exists(self._collection_name):
            return []
        conditions: list[Any] = []
        if loinc_code and loinc_code.strip():
            conditions.append(
                FieldCondition(key="loinc_codes", match=MatchValue(value=loinc_code.strip()))
            )
        if umls_cui and umls_cui.strip():
            conditions.append(
                FieldCondition(key="umls_cuis", match=MatchValue(value=umls_cui.strip()))
            )
        if not conditions:
            return []

        points, _ = self._client.scroll(
            collection_name=self._collection_name,
            scroll_filter=Filter(should=conditions),
            limit=max(limit * 4, 24),
            with_payload=True,
            with_vectors=False,
        )
        chunks = [KBChunk.model_validate(pt.payload) for pt in points if pt.payload]
        # Prefer intro/definition chunks (chunk_index=0) over trailing reference/link chunks.
        chunks.sort(key=lambda c: (c.chunk_index, c.source_type.value, c.doc_id))
        return chunks[:limit]

    def close(self) -> None:
        self._client.close()
