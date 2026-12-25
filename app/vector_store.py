"""Local FAISS vector store.

Qdrant Cloud integration is intentionally disabled.
This module does not import, initialize, or communicate with Qdrant.
"""

from __future__ import annotations

import faiss
import numpy as np
import os
from pathlib import Path

from .config import (
    DENSE_RETRIEVAL_BACKEND,
    EMBEDDING_DIMENSION,
    EMBEDDING_MODEL,
    FAISS_QUANTIZE,
    FAISS_NLIST,
    FAISS_M,
    FAISS_NBITS,
)


class VectorStore:
    """Local FAISS vector store with optional memory-efficient quantization."""

    def __init__(
        self,
        collection_name: str | None = None,
        embedding_model: str = EMBEDDING_MODEL,
        embedding_dimension: int = EMBEDDING_DIMENSION,
    ):
        if DENSE_RETRIEVAL_BACKEND != "local":
            raise ValueError(
                "Only local FAISS retrieval is supported. "
                "Set dense_retrieval_backend: local in config.yaml."
            )

        self.backend = "local"
        self.embedding_model = embedding_model
        self.embedding_dimension = embedding_dimension
        self.collection_name = collection_name or "tender_dense"

        self.index = None
        self.client = None
        self.items = []

    @staticmethod
    def _valid_items(items):
        return [
            item for item in items
            if (
                item.get("type") in {"text", "table"}
                and isinstance(item.get("text"), str)
                and item["text"].strip()
            )
        ]

    def _build_faiss(self):
        """Build local FAISS index with optional IVFPQ quantization."""

        indexed_items = []
        embeddings = []

        for item in self.items:
            embedding = item.get("embedding")

            if embedding is None:
                continue

            vector = np.asarray(embedding, dtype=np.float32)

            if vector.ndim != 1:
                raise ValueError("Document embedding must be one-dimensional.")

            if vector.shape[0] != self.embedding_dimension:
                raise ValueError(
                    f"Expected embedding dimension {self.embedding_dimension}, "
                    f"got {vector.shape[0]}."
                )

            indexed_items.append(item)
            embeddings.append(vector)

        # Keep FAISS indices and their associated items aligned.
        self.items = indexed_items

        if not embeddings:
            self.index = faiss.IndexFlatL2(self.embedding_dimension)
            return

        embeddings = np.ascontiguousarray(
            np.vstack(embeddings),
            dtype=np.float32,
        )

        dimension = embeddings.shape[1]

        if (
            FAISS_QUANTIZE
            and FAISS_NLIST > 0
            and FAISS_M > 0
            and dimension % FAISS_M == 0
            and len(embeddings) >= FAISS_NLIST * 10
        ):
            quantizer = faiss.IndexFlatL2(dimension)

            index = faiss.IndexIVFPQ(
                quantizer,
                dimension,
                FAISS_NLIST,
                FAISS_M,
                FAISS_NBITS,
            )

            index.train(embeddings)
            self.index = index

        else:
            self.index = faiss.IndexFlatL2(dimension)

        self.index.add(embeddings)

    def build(self, texts_or_items, items=None):
        """Build the local dense vector index supporting (items) or (texts, items)."""
        if items is not None:
            self.items = self._valid_items(items)
        else:
            if isinstance(texts_or_items, list) and len(texts_or_items) > 0 and isinstance(texts_or_items[0], dict):
                self.items = self._valid_items(texts_or_items)
            else:
                self.items = self._valid_items(texts_or_items if isinstance(texts_or_items, list) else [])

        self._build_faiss()

    def search(self, query_embedding, k=5):
        """Search the local FAISS index."""

        return self._search_faiss(query_embedding, k)

    def _search_faiss(self, query_embedding, k=5):
        if self.index is None or k <= 0:
            return []

        query_embedding = np.asarray(
            query_embedding,
            dtype=np.float32,
        )

        if query_embedding.ndim != 1:
            raise ValueError(
                "Query embedding must be a one-dimensional vector."
            )

        if query_embedding.shape[0] != self.index.d:
            raise ValueError(
                "Query embedding dimension does not match the FAISS index."
            )

        k = min(int(k), self.index.ntotal)

        if k <= 0:
            return []

        query = np.ascontiguousarray(
            query_embedding.reshape(1, -1),
            dtype=np.float32,
        )

        distances, indices = self.index.search(query, k)

        results = []

        for idx in indices[0]:
            if idx != -1:
                item = dict(self.items[int(idx)])
                item.pop("embedding", None)
                results.append(item)

        return results

    def save(self, path):
        """Save the local FAISS index atomically."""

        if self.index is None:
            raise RuntimeError(
                "Cannot save a vector store before building it."
            )

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        temp_path = path.with_name(path.name + ".tmp")

        try:
            faiss.write_index(
                self.index,
                str(temp_path),
            )

            os.replace(
                temp_path,
                path,
            )

        finally:
            if temp_path.exists():
                temp_path.unlink()

    def load(self, path, items):
        """Load local FAISS index from disk."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"FAISS index file not found: {path}")

        self.index = faiss.read_index(str(path))
        self.items = self._valid_items(items)

    def count(self):
        """Return total indexed vectors."""
        if self.index is None:
            return 0
        return int(self.index.ntotal)
