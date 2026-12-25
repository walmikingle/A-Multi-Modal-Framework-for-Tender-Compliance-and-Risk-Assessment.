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

        # Initialize retrievers based on config
        self._init_retrievers()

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
            self.pdf_path, parser=PARSER, config_fingerprint=self.config_fingerprint
        ):
            try:
                self.items = self.cache.load_items(self.pdf_path)
                self._validate_items()

                # Generate document embeddings before building the FAISS index.
                self.embedding_service.embed_items(self.items)

                # Initialize vector store
                self.vector_store = VectorStore(
                    collection_name=self.vector_collection,
                    embedding_model=EMBEDDING_MODEL,
                )

                # For local backend, load FAISS index
                if DENSE_RETRIEVAL_BACKEND == "local":
                    self.vector_store.load(
                        self.cache_path / "faiss.index",
                        self.items,
                    )

                # Initialize retrievers
                self._init_retrievers()

                logger.info("Loaded valid document cache | PDF=%s", self.pdf_path)
                return
            except (OSError, EOFError, pickle.UnpicklingError, RuntimeError, TypeError, ValueError):
                # The metadata was valid but an artifact was corrupt or incompatible.
                # Rebuilding is safer than serving an incomplete retrieval index.
                logger.exception("Cache load failed; rebuilding | PDF=%s", self.pdf_path)

        self._build_indexes()

    def _build_indexes(self):
        document_output_dir = get_document_output_dir(self.pdf_path, DATA_DIR)
        self.items = process_pdf(
            self.pdf_path,
            document_output_dir,
            get_text_splitter(),
            parser=PARSER,
        )
        self._validate_items()

        # Initialize vector store
        self.vector_store = VectorStore(
            collection_name=self.vector_collection,
            embedding_model=EMBEDDING_MODEL,
        )

        # Build vector index
        self.vector_store.build(self.items)

        # Initialize retrievers after vector store is built
        self._init_retrievers()

        # Clear embeddings from items to save memory (they're in FAISS/Qdrant)
        if CLEAR_EMBEDDINGS_AFTER_INDEX and DENSE_RETRIEVAL_BACKEND == "local":
            for item in self.items:
                item.pop("embedding", None)

        # Metadata is written last, so a failed index build never appears as a hit.
        self.cache.save_items(self.pdf_path, self.items)
        self.cache.save_metadata(
            self.pdf_path,
            len(self.items),
            parser=PARSER,
            config_fingerprint=self.config_fingerprint,
        )
        logger.info(
            "Built document indexes | Items=%s | Vectors=%s",
            len(self.items),
            self.vector_store.count(),
        )

    def _init_retrievers(self):
        """Initialize all retrievers based on config."""
        # Keyword search (BM25) - always local, very lightweight
        if ENABLE_KEYWORD_RETRIEVAL:
            self.keyword_search = KeywordSearch(self.items)
            if self.keyword_search.count() == 0:
                self.keyword_search.build()
        else:
            self.keyword_search = None

        # ColBERT multivector retrieval (cloud only)
        self.colbert_search = ColBERTSearch(self.items)
        if self.colbert_search.enabled and self.colbert_search.count() == 0:
            self.colbert_search.build()

        # SPLADE sparse retrieval (optional, local)
        self.sparse_search = SparseSearch(self.items)

    def _build_item_lookup(self):
        self._text_chunks_by_page = defaultdict(list)
        for item in self.items:
            if item.get("type") == "text" and item.get("chunk_index") is not None:
                self._text_chunks_by_page[item.get("page")].append(item)
        for chunks in self._text_chunks_by_page.values():
            chunks.sort(key=lambda item: item["chunk_index"])

    @staticmethod
    def _query_variants(question):
        """Keep the full question and add independent facets for long multi-part asks."""
        words = re.findall(r"\w+", question, flags=re.UNICODE)
        if len(words) < 18:
            return [question]

        clauses = re.split(r"[;?]|\b(?:and also|as well as|additionally)\b", question, flags=re.I)
        variants = [question]
        for clause in clauses:
            clause = clause.strip(" ,:-")
            if len(re.findall(r"\w+", clause, flags=re.UNICODE)) >= 5 and clause not in variants:
                variants.append(clause)
            if len(variants) == 3:
                break
        return variants

    @classmethod
    def _fuse_results(cls, result_sets):
        """Fuse ranked lists with RRF so agreement is rewarded without score mixing."""
        fused = {}
        for source, results in result_sets.items():
            for rank, item in enumerate(results, start=1):
                key = cls._item_key(item)
                if key not in fused:
                    fused[key] = {"item": dict(item), "ranks": {}}
                fused[key]["ranks"].setdefault(source, rank)

        candidates = []
        for record in fused.values():
            result = record["item"]
            ranks = record["ranks"]
            result["retrieval_sources"] = sorted(ranks)
            result["retrieval_rrf_score"] = sum(1.0 / (RRF_K + rank) for rank in ranks.values())
            result["retrieval_best_rank"] = min(ranks.values())
            candidates.append(result)

        candidates.sort(
            key=lambda item: (-item["retrieval_rrf_score"], item["retrieval_best_rank"])
        )
        # Each retriever contributes at most RETRIEVAL_TOP_K candidates. The cap
        # keeps long-question facets from causing an unbounded cross-encoder pass.
        return candidates[: RETRIEVAL_TOP_K * 3]

    def _retrieve(self, question):
        dense_results = []
        keyword_results = []
        colbert_results = []
        sparse_results = []

        for variant in self._query_variants(question):
            # 1. Dense semantic retrieval
            query_embedding = self.embedding_service.embed(variant)

            dense_results.extend(
                self.vector_store.search(
                    query_embedding,
                    RETRIEVAL_TOP_K,
                )
            )

            # 2. BM25 keyword retrieval (if enabled)
            if self.keyword_search:
                keyword_results.extend(
                    self.keyword_search.search(
                        variant,
                        RETRIEVAL_TOP_K,
                    )
                )

            # 3. ColBERT multivector retrieval (if enabled)
            if self.colbert_search.enabled:
                colbert_results.extend(
                    self.colbert_search.search(
                        variant,
                        RETRIEVAL_TOP_K,
                    )
                )

            # 4. SPLADE sparse retrieval (if enabled)
            if self.sparse_search.enabled:
                sparse_results.extend(
                    self.sparse_search.search(
                        variant,
                        RETRIEVAL_TOP_K,
                    )
                )

        # Build result sets dict dynamically based on enabled retrievers
        result_sets = {"dense": dense_results}
        if self.keyword_search:
            result_sets["keyword"] = keyword_results
        if self.colbert_search.enabled:
            result_sets["colbert"] = colbert_results
        if self.sparse_search.enabled:
            result_sets["sparse"] = sparse_results

        candidate_pool = self._fuse_results(result_sets)

        return (
            candidate_pool,
            dense_results,
            keyword_results,
            colbert_results,
            sparse_results,
        )

    @staticmethod
    def _is_table_query(question):
        normalized = question.casefold()
        table_terms = (
            "material schedule",
            "material list",
            "schedule of quantities",
            "bill of quantities",
            "boq",
            "rate schedule",
            "price schedule",
        )
        list_intent = (
            "list",
            "all ",
            "show",
            "display",
            "enumerate",
            "which items",
            "give me",
            "provide",
        )
        return any(term in normalized for term in table_terms) and any(
            term in normalized for term in list_intent
        )

    def _table_context(self, reranked_results):
        candidates = [item for item in reranked_results if item.get("type") == "table"]
        if not candidates:
            return []

        table_scores = defaultdict(float)
        for rank, item in enumerate(candidates, start=1):
            table_index = item.get("table_index")
            if table_index is not None:
                table_scores[table_index] += 1.0 / rank
        if not table_scores:
            return []

        selected_table = max(table_scores, key=table_scores.get)
        rows = [
            item
            for item in self.items
            if item.get("type") == "table" and item.get("table_index") == selected_table
        ]
        return sorted(rows, key=lambda item: item.get("row_index", -1))

    def _adjacent_text_chunks(self, item):
        if item.get("type") != "text" or item.get("chunk_index") is None:
            return []
        page_chunks = self._text_chunks_by_page.get(item.get("page"), [])
        for position, candidate in enumerate(page_chunks):
            if self._item_key(candidate) == self._item_key(item):
                return page_chunks[max(0, position - 1) : position] + page_chunks[
                    position + 1 : position + 2
                ]
        return []

    def _build_context_items(self, question, reranked_results):
        """Add structure/nearby text for synthesis without polluting displayed ranks."""
        context_items = []
        if self._is_table_query(question):
            context_items.extend(self._table_context(reranked_results))

        for item in reranked_results:
            context_items.append(item)
            if not self._is_table_query(question):
                context_items.extend(self._adjacent_text_chunks(item))

        unique_items = []
        seen = set()
        for item in context_items:
            key = self._item_key(item)
            if key not in seen:
                seen.add(key)
                unique_items.append(item)
        return unique_items

    def ask(self, question):
        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question must be a non-empty string.")
        question = question.strip()
        logger.info("Query received | Question=%s", question)

        candidate_pool, dense_results, keyword_results, colbert_results, sparse_results = self._retrieve(
            question
        )
        if not candidate_pool:
            raise RuntimeError("No retrieval candidates were produced for this document.")

        reranked_results = self.reranker.rerank(question, candidate_pool, RERANK_TOP_K)
        context_items = self._build_context_items(question, reranked_results)
        final_answer = self.generator.generate(question, context_items)

        logger.info(
            "Query completed | Candidates=%s | Reranked=%s | Context=%s",
            len(candidate_pool),
            len(reranked_results),
            len(context_items),
        )
        return {
            "answer": final_answer,
            "candidate_count": len(candidate_pool),
            "reranked_results": reranked_results,

            # Kept for backward compatibility with the existing UI/API.
            "faiss_results": dense_results,

            "bm25_results": keyword_results,

            # New cloud ColBERT channel.
            "colbert_results": colbert_results,

            # SPLADE channel.
            "splade_results": sparse_results,
        }