"""SPLADE sparse retrieval with validated disk caching."""

import pickle
from pathlib import Path

import torch
from sentence_transformers import SparseEncoder

from .config import (
    ENABLE_SPARSE_RETRIEVAL,
    SPARSE_BATCH_SIZE,
    SPARSE_DOCUMENT_MAX_ACTIVE_DIMS,
    SPARSE_MODEL,
    SPARSE_QUERY_MAX_ACTIVE_DIMS,
)


class SparseSearch:
    """SPLADE sparse retrieval with optional cached embeddings."""

    def __init__(
        self,
        items,
        cached_embeddings=None,
    ):
        self.enabled = ENABLE_SPARSE_RETRIEVAL

        if not self.enabled:
            self.model = None
            self.items = []
            self.document_embeddings = None
            return

        self.items = [
            item
            for item in items
            if item.get("type") in {"text", "table"}
            and isinstance(item.get("text"), str)
            and item["text"].strip()
        ]

        if not self.items:
            raise ValueError(
                "No text or table items available for sparse retrieval."
            )

        print("Loading sparse retrieval model...")

        self.model = SparseEncoder(
            SPARSE_MODEL,
            device="cpu",
        )

        print(
            f"Sparse search using {len(self.items)} documents."
        )

        # Validate cached embedding alignment before accepting it.
        if cached_embeddings is not None:
            cached_shape = getattr(
                cached_embeddings,
                "shape",
                None,
            )

            cached_count = (
                int(cached_shape[0])
                if cached_shape is not None and len(cached_shape) >= 1
                else None
            )

            if cached_count != len(self.items):
                print(
                    "Cached SPLADE embeddings are incompatible. "
                    f"Cached rows={cached_count}, "
                    f"expected rows={len(self.items)}. "
                    "Regenerating embeddings."
                )

                cached_embeddings = None

        if cached_embeddings is not None:
            print("Loading validated cached sparse embeddings...")

            self.document_embeddings = cached_embeddings

            print("Cached sparse document embeddings loaded.")

        else:
            self._build_embeddings()

    def _build_embeddings(self):
        """Generate SPLADE document embeddings in batches."""

        print("Generating sparse document embeddings...")

        documents = [
            item["text"]
            for item in self.items
        ]

        batches = []
        total_documents = len(documents)

        batch_size = max(1, int(SPARSE_BATCH_SIZE))

        for start in range(
            0,
            total_documents,
            batch_size,
        ):
            end = min(
                start + batch_size,
                total_documents,
            )

            batch = documents[start:end]

            print(
                f"Generating sparse embeddings "
                f"for documents {start + 1}-{end} "
                f"of {total_documents}..."
            )

            batch_embeddings = self.model.encode_document(
                batch,
                max_active_dims=SPARSE_DOCUMENT_MAX_ACTIVE_DIMS,
            )

            batches.append(batch_embeddings)

        self.document_embeddings = self._combine_embeddings(
            batches
        )

        actual_count = int(
            self.document_embeddings.shape[0]
        )

        if actual_count != len(self.items):
            raise ValueError(
                "SPLADE embedding count mismatch: "
                f"generated {actual_count}, "
                f"expected {len(self.items)}."
            )

        print("Sparse document embeddings ready.")

    @staticmethod
    def _combine_embeddings(batches):

        if not batches:
            raise ValueError(
                "No sparse embedding batches were generated."
            )

        if len(batches) == 1:
            return batches[0]

        if all(
            isinstance(batch, torch.Tensor)
            and batch.layout == torch.sparse_coo
            for batch in batches
        ):
            combined = torch.cat(
                batches,
                dim=0,
            )

            return combined.coalesce()

        try:
            return torch.cat(
                batches,
                dim=0,
            )

        except Exception as exc:
            raise TypeError(
                "Unsupported sparse embedding batch type."
            ) from exc

    def save(self, path):
        """Save sparse document embeddings."""

        if not self.enabled:
            return

        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        temp_path = path.with_name(path.name + ".tmp")

        try:
            with open(temp_path, "wb") as file:
                pickle.dump(
                    self.document_embeddings,
                    file,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

            temp_path.replace(path)

        finally:
            if temp_path.exists():
                temp_path.unlink()

        print("Sparse embeddings saved.")

    @staticmethod
    def load_embeddings(path):

        with open(path, "rb") as file:
            return pickle.load(file)

    def search(self, query, k=5):

        if not self.enabled:
            return []

        query_embedding = self.model.encode_query(
            [query],
            max_active_dims=SPARSE_QUERY_MAX_ACTIVE_DIMS,
        )

        scores = self.model.similarity(
            query_embedding,
            self.document_embeddings,
        )[0]

        k = min(k, len(self.items))

        if k <= 0:
            return []

        top_indices = scores.argsort(
            descending=True
        )[:k]

        results = []

        for index in top_indices:
            index = index.item()

            item = dict(self.items[index])

            item["sparse_score"] = scores[index].item()

            results.append(item)

        return results

    def count(self):
        if not self.enabled:
            return 0

        return len(self.items)