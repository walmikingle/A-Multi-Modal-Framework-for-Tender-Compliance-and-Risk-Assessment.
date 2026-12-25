"""Embedding service with lazy loading support."""

from sentence_transformers import SentenceTransformer

from .config import (
    EMBEDDING_MODEL,
    EMBEDDING_BATCH_SIZE,
    LAZY_LOAD_MODELS,
)


class EmbeddingService:
    """Embedding service with optional lazy loading."""

    def __init__(self):
        self._model = None
        self._model_name = EMBEDDING_MODEL

        if not LAZY_LOAD_MODELS:
            self._load_model()

    def _load_model(self):
        if self._model is None:
            print(f"Loading embedding model: {self._model_name}...")
            self._model = SentenceTransformer(self._model_name)
            print("Embedding model loaded.")

    @property
    def model(self):
        if self._model is None:
            self._load_model()
        return self._model

    def embed(self, text):
        """Embed a single text (for queries)."""
        return self.model.encode(
            text,
            convert_to_numpy=True,
            normalize_embeddings=True
        ).astype("float32")

    def embed_items(self, items):
        """Embed multiple items (for indexing)."""
        # Filter items that need embedding
        items_to_embed = [
            item for item in items
            if item["type"] in {"text", "table"}
            and item.get("embedding") is None
        ]

        if not items_to_embed:
            return items

        texts = [item["text"] for item in items_to_embed]

        # Batch encode
        embeddings = self.model.encode(
            texts,
            batch_size=EMBEDDING_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        ).astype("float32")

        # Assign back to items
        embed_idx = 0
        for item in items:
            if item["type"] in {"text", "table"} and item.get("embedding") is None:
                item["embedding"] = embeddings[embed_idx]
                embed_idx += 1

        return items

    def clear_model(self):
        """Free model memory if needed."""
        if self._model is not None:
            del self._model
            self._model = None
            import gc
            gc.collect()