"""End-to-end, grounded RAG pipeline for a single tender document."""
from .embeddings import EmbeddingService
from collections import defaultdict
from pathlib import Path
import pickle
import re

from .cache import DocumentCache, create_config_fingerprint
from .chunker import get_text_splitter
from .colbert_search import ColBERTSearch
from .config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    CLEAR_EMBEDDINGS_AFTER_INDEX,
    COLBERT_RETRIEVAL_BACKEND,
    DENSE_RETRIEVAL_BACKEND,
    EMBEDDING_MODEL,
    ENABLE_KEYWORD_RETRIEVAL,
    ENABLE_SPARSE_RETRIEVAL,
    PARSER,
    RERANK_TOP_K,
    RERANKER_MODEL,
    RETRIEVAL_TOP_K,
    RRF_K,
    SPARSE_BATCH_SIZE,
    SPARSE_DOCUMENT_MAX_ACTIVE_DIMS,
    SPARSE_MODEL,
    SPARSE_QUERY_MAX_ACTIVE_DIMS,
    DATA_DIR,
)
from .generator import Generator
from .keyword_search import KeywordSearch
from .logger import logger
from .parser import get_document_output_dir, process_pdf
from .reranker import Reranker
from .sparse_search import SparseSearch
from .vector_store import VectorStore


class RAGPipeline:
    """Build or load one document's indexes and answer questions against them."""

    def __init__(self, pdf_path):
        self.pdf_path = Path(pdf_path).resolve()
        if not self.pdf_path.is_file():
            raise FileNotFoundError(f"PDF file not found: {self.pdf_path}")

        self.cache = DocumentCache(DATA_DIR / "cache")
        self.cache_path = self.cache.get_cache_path(self.pdf_path)
        # Use the existing document cache hash as the stable Qdrant collection ID.
        self.vector_collection = f"tender_dense_{self.cache_path.name}"
        self.config_fingerprint = create_config_fingerprint(self._cache_config())
        self.embedding_service = EmbeddingService()

        logger.info("Initializing RAG pipeline | PDF=%s | Parser=%s", self.pdf_path, PARSER)
        self._load_or_build_indexes()
        self._validate_items()
        self._build_item_lookup()

        # Initialize retrievers exactly once.
        self._init_retrievers()

        # Persist all cache artifacts after successful initialization.
        self._save_cache_artifacts()

        self.reranker = Reranker()
        self.generator = Generator()

        logger.info(
            "RAG pipeline ready | Items=%s | Dense=%s | BM25=%s | ColBERT=%s | SPLADE=%s",
            len(self.items),
            self.vector_store.count() if hasattr(self.vector_store, 'count') else "N/A",
            self.keyword_search.count() if hasattr(self.keyword_search, 'count') else "N/A",
            self.colbert_search.count() if hasattr(self.colbert_search, 'count') else "N/A",
            self.sparse_search.count() if hasattr(self.sparse_search, 'count') else "N/A",
        )

    @staticmethod
    def _item_key(item):
        """Stable identity used across independently copied retrieval results."""
        path = item.get("path")
        if path:
            return (item.get("type"), str(path))
        return (
            item.get("type"),
            item.get("page"),
            item.get("table_index"),
            item.get("row_index"),
            item.get("chunk_index"),
            item.get("text", ""),
        )

    def _cache_config(self):
        return {
            "parser": PARSER,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "embedding_model": EMBEDDING_MODEL,
            "sparse_model": SPARSE_MODEL,
            "sparse_query_max_active_dims": SPARSE_QUERY_MAX_ACTIVE_DIMS,
            "sparse_batch_size": SPARSE_BATCH_SIZE,
            "dense_vector_store": DENSE_RETRIEVAL_BACKEND,
            "dense_embedding_backend": "qdrant_cloud_inference" if DENSE_RETRIEVAL_BACKEND == "cloud" else "local",
            "colbert_backend": COLBERT_RETRIEVAL_BACKEND,
            "enable_sparse": ENABLE_SPARSE_RETRIEVAL,
            "enable_keyword": ENABLE_KEYWORD_RETRIEVAL,
        }

    def _validate_items(self):
        searchable = [
            item
            for item in self.items
            if item.get("type") in {"text", "table"}
            and isinstance(item.get("text"), str)
            and item["text"].strip()
        ]
        if not searchable:
            raise ValueError(
                "No searchable text was extracted from this PDF. Use a PDF with "
                "embedded text or enable/configure OCR before indexing it."
            )

    def _load_or_build_indexes(self):

        if self.cache.exists(
            self.pdf_path,
            parser=PARSER,
            config_fingerprint=self.config_fingerprint,
        ):

            try:
                self.items = self.cache.load_items(
                    self.pdf_path
                )

                self._validate_items()

            except (
                OSError,
                EOFError,
                pickle.UnpicklingError,
                RuntimeError,
                TypeError,
                ValueError,
            ):
                logger.exception(
                    "Parsed-item cache is invalid; reparsing PDF | PDF=%s",
                    self.pdf_path,
                )

                self._build_indexes()
                return

            logger.info(
                "Loaded parsed document items from cache | PDF=%s",
                self.pdf_path,
            )

            self.vector_store = VectorStore(
                collection_name=self.vector_collection,
                embedding_model=EMBEDDING_MODEL,
            )

            if DENSE_RETRIEVAL_BACKEND == "local":

                try:
                    self.vector_store.load(
                        self.cache_path / "faiss.index",
                        self.items,
                    )

                    logger.info(
                        "Loaded valid FAISS index | Vectors=%s",
                        self.vector_store.count(),
                    )

                except (
                    OSError,
                    RuntimeError,
                    TypeError,
                    ValueError,
                ):

                    logger.warning(
                        "FAISS cache missing, corrupt, or misaligned. "
                        "Rebuilding from cached parsed items.",
                        exc_info=True,
                    )

                    self._build_dense_index()

            else:
                self._build_dense_index()

            return

        logger.info(
            "No valid parsed-item cache found. Processing PDF | PDF=%s",
            self.pdf_path,
        )

        self._build_indexes()

    def _build_indexes(self):
        """Parse the PDF and construct the dense index."""

        document_output_dir = get_document_output_dir(
            self.pdf_path,
            DATA_DIR,
        )

        self.items = process_pdf(
            self.pdf_path,
            document_output_dir,
            get_text_splitter(),
            parser=PARSER,
        )

        self._validate_items()

        self._build_dense_index()


    def _build_dense_index(self):
        """
        Build the dense index from parsed items.

        This method also repairs stale FAISS indexes using cached
        parsed items, without running process_pdf again.
        """
        self.vector_store = VectorStore(
            collection_name=self.vector_collection,
            embedding_model=EMBEDDING_MODEL,
        )

        texts = [
            item["text"]
            for item in self.items
            if item.get("type") in {"text", "table"}
            and isinstance(item.get("text"), str)
            and item["text"].strip()
        ]

        logger.info(
            "Building dense index | Items=%s",
            len(texts),
        )

        self.vector_store.build(
            texts,
            self.items,
        )

        if CLEAR_EMBEDDINGS_AFTER_INDEX:
            self.embedding_service.clear_model()

    def _init_retrievers(self):
        """Initialize keyword, sparse, and ColBERT retrievers."""
        self.keyword_search = KeywordSearch(self.items)

        if ENABLE_SPARSE_RETRIEVAL:
            self.sparse_search = SparseSearch(
                self.items,
                self.cache,
                self.pdf_path,
            )
        else:
            class DummySparseSearch:
                def count(self): return 0
                def search(self, *args, **kwargs): return []
            self.sparse_search = DummySparseSearch()

        if COLBERT_RETRIEVAL_BACKEND != "disabled":
            self.colbert_search = ColBERTSearch(self.items, self.cache_path)
        else:
            class DummyColBERT:
                def count(self): return 0
                def search(self, *args, **kwargs): return []
            self.colbert_search = DummyColBERT()

    def _build_item_lookup(self):
        """Build stable O(1) item lookup dictionary."""
        self._item_map = {}
        for item in self.items:
            key = self._item_key(item)
            if key not in self._item_map:
                self._item_map[key] = item

    def _save_cache_artifacts(self):
        """Save items and indexes to cache."""
        self.cache.save_items(self.pdf_path, self.items)
        if DENSE_RETRIEVAL_BACKEND == "local" and hasattr(self.vector_store, "save"):
            self.vector_store.save(self.cache_path / "faiss.index")

        self.cache.save_metadata(
            self.pdf_path,
            item_count=len(self.items),
            parser=PARSER,
            config_fingerprint=self.config_fingerprint,
        )

    def ask(self, question: str) -> str:
        """Answer a question against the indexed tender document using RAG."""
        query_embedding = self.embedding_service.embed(question)
        dense_results = self.vector_store.search(query_embedding, k=RETRIEVAL_TOP_K)
        keyword_results = self.keyword_search.search(question, k=RETRIEVAL_TOP_K)

        # Merge results via RRF or fallback
        combined_results = dense_results + keyword_results
        seen = set()
        unique_results = []
        for item in combined_results:
            key = self._item_key(item)
            if key not in seen:
                seen.add(key)
                unique_results.append(item)

        # Rerank if available
        if hasattr(self, "reranker") and unique_results:
            try:
                reranked = self.reranker.rerank(question, unique_results, top_k=RERANK_TOP_K)
                evidence = [item for item, score in reranked]
            except Exception:
                evidence = unique_results[:RERANK_TOP_K]
        else:
            evidence = unique_results[:RERANK_TOP_K]

        return self.generator.generate(question, evidence)
