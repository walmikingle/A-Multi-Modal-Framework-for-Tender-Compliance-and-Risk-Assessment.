"""Multi-document retrieval using per-document indexes from Qdrant Cloud.

This module provides document-aware retrieval for multi-document queries
by maintaining separate Qdrant collections per document.
"""

from __future__ import annotations

import hashlib
import re
import time
from pathlib import Path
from collections import defaultdict

import psutil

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
from .cache import DocumentCache, create_config_fingerprint
from .chunker import get_text_splitter
from .colbert_search import ColBERTSearch
from .embeddings import EmbeddingService
from .generator import Generator
from .keyword_search import KeywordSearch
from .logger import logger
from .parser import get_document_output_dir, process_pdf
from .reranker import Reranker
from .sparse_search import SparseSearch
from .vector_store import VectorStore


PROCESS = psutil.Process()


def get_ram_mb():
    return PROCESS.memory_info().rss / (1024 * 1024)


class MultiDocumentPipeline:
    """Multi-document RAG pipeline with per-document Qdrant collections."""

    def __init__(self, pdf_paths):
        self.pdf_paths = [Path(p).resolve() for p in pdf_paths]

        self.initial_ram_mb = get_ram_mb()

        print(
            f"\nRAM before loading documents: "
            f"{self.initial_ram_mb:.2f} MB"
        )

        logger.info(
            "Initializing multi-document RAG | "
            f"Documents={len(pdf_paths)} | "
            f"Parser={PARSER}"
        )

        # ----------------------------------------------------
        # CACHE CONFIGURATION
        # ----------------------------------------------------

        cache_config = {
            "parser": PARSER,
            "chunk_size": CHUNK_SIZE,
            "chunk_overlap": CHUNK_OVERLAP,
            "embedding_model": EMBEDDING_MODEL,
            "sparse_model": SPARSE_MODEL,
            "sparse_document_max_active_dims": SPARSE_DOCUMENT_MAX_ACTIVE_DIMS,
            "sparse_query_max_active_dims": SPARSE_QUERY_MAX_ACTIVE_DIMS,
            "sparse_batch_size": SPARSE_BATCH_SIZE,
            "dense_vector_store": DENSE_RETRIEVAL_BACKEND,
            "colbert_backend": COLBERT_RETRIEVAL_BACKEND,
            "enable_sparse": ENABLE_SPARSE_RETRIEVAL,
            "enable_keyword": ENABLE_KEYWORD_RETRIEVAL,
        }

        config_fingerprint = create_config_fingerprint(cache_config)

        cache_dir = Path(DATA_DIR) / "cache"

        self.cache = DocumentCache(cache_dir)

        # ----------------------------------------------------
        # LOAD ALL DOCUMENT CACHES
        # ----------------------------------------------------

        all_items = []
        # Shared embedding service for document indexing and query retrieval.
        self.embedding_service = EmbeddingService()

        print("\n" + "=" * 70)
        print("LOADING MULTIPLE TENDER DOCUMENTS")
        print("=" * 70)

        load_start = time.perf_counter()

        self.document_groups = {}
        self.document_vector_stores = {}
        self.document_keyword_searches = {}
        self.document_colbert_searches = {}
        self.document_sparse_searches = {}

        for pdf_path in self.pdf_paths:

            print(
                f"\nLoading: {pdf_path.name}"
            )

            if not self.cache.exists(
                pdf_path,
                parser=PARSER,
                config_fingerprint=config_fingerprint,
            ):
                raise RuntimeError(
                    f"Valid cache not found for "
                    f"{pdf_path.name}"
                )

            items = self.cache.load_items(pdf_path)

            # Cached documents need embeddings before rebuilding their FAISS indexes.
            self.embedding_service.embed_items(items)

            # Add document identity
            for item in items:
                item_copy = dict(item)
                item_copy["document"] = pdf_path.name
                all_items.append(item_copy)

            self.document_groups[pdf_path.name] = items

            print(
                f"  Total items      : {len(items)}"
            )
            print(
                f"  Parser           : {PARSER}"
            )
            print(
                "  Cache            : VALID"
            )

        self.items = all_items

        # ----------------------------------------------------
        # BUILD PER-DOCUMENT INDEXES
        # ----------------------------------------------------
        print(
            f"RAM after loading document caches: "
            f"{get_ram_mb():.2f} MB"
        )

        # Dense vector stores (per document for document-scoped retrieval)
        print("\nBuilding per-document dense vector stores...")

        for doc_name, doc_items in self.document_groups.items():
            collection_name = f"tender_dense_{doc_name}_{hashlib.sha256(doc_name.encode()).hexdigest()[:8]}"
            store = VectorStore(
                collection_name=collection_name,
                embedding_model=EMBEDDING_MODEL,
            )
            store.build(doc_items)
            self.document_vector_stores[doc_name] = store

        # Global vector store for cross-document retrieval
        self.vector_store = VectorStore(
            collection_name=f"tender_dense_global_{hashlib.sha256(str(sorted(self.document_groups.keys())).encode()).hexdigest()[:8]}",
            embedding_model=EMBEDDING_MODEL,
        )
        self.vector_store.build(self.items)

        print(
            f"RAM after dense vector stores: "
            f"{get_ram_mb():.2f} MB"
        )

        # BM25 keyword search (global + per document)
        if ENABLE_KEYWORD_RETRIEVAL:
            print("\nBuilding keyword search indexes...")
            self.keyword_search = KeywordSearch(self.items)
            for doc_name, doc_items in self.document_groups.items():
                self.document_keyword_searches[doc_name] = KeywordSearch(doc_items)
            print(
                f"RAM after BM25 indexes: "
                f"{get_ram_mb():.2f} MB"
            )
        else:
            self.keyword_search = None

        # ColBERT (per document, cloud only)
        if COLBERT_RETRIEVAL_BACKEND == "cloud":
            print("\nInitializing ColBERT searches...")
            for doc_name, doc_items in self.document_groups.items():
                self.document_colbert_searches[doc_name] = ColBERTSearch(doc_items)
                if self.document_colbert_searches[doc_name].enabled and self.document_colbert_searches[doc_name].count() == 0:
                    self.document_colbert_searches[doc_name].build()

            # Global ColBERT
            self.colbert_search = ColBERTSearch(self.items)
            if self.colbert_search.enabled and self.colbert_search.count() == 0:
                self.colbert_search.build()

        # SPLADE (global only for now)
        if ENABLE_SPARSE_RETRIEVAL:
            print("\nInitializing SPLADE search...")
            self.sparse_search = SparseSearch(self.items)
        else:
            self.sparse_search = SparseSearch(self.items)  # Will be disabled internally


        # ----------------------------------------------------
        # RERANKER
        # ----------------------------------------------------

        print(
            "Loading re-ranker..."
        )

        self.reranker = Reranker()

        print(
            f"RAM after reranker: "
            f"{get_ram_mb():.2f} MB"
        )

        # ----------------------------------------------------
        # LLM
        # ----------------------------------------------------

        print(
            "Initializing LLM generator..."
        )

        self.generator = Generator()

        print(
            f"RAM after all services initialized: "
            f"{get_ram_mb():.2f} MB"
        )

        # ----------------------------------------------------
        # SUMMARY
        # ----------------------------------------------------

        print("\n" + "=" * 70)
        print("MULTI-DOCUMENT RAG READY")
        print("=" * 70)

        print(
            f"Documents loaded : {len(self.pdf_paths)}"
        )

        print(
            f"Total items      : {len(self.items)}"
        )

        print(
            f"Dense vectors    : "
            f"{self.vector_store.count()}"
        )

        if self.keyword_search:
            print(
                f"BM25 documents   : "
                f"{self.keyword_search.count()}"
            )

        print(
            "=" * 70
        )

        logger.info(
            "Multi-document RAG ready | "
            f"Documents={len(self.pdf_paths)} | "
            f"Items={len(self.items)} | "
            f"DenseVectors="
            f"{self.vector_store.count()}"
        )

    @staticmethod
    def _item_key(item):
        """Create a stable logical identity for a document item."""
        return (
            item.get("type"),
            item.get("document"),
            item.get("page"),
            item.get("table_index"),
            item.get("row_index"),
            item.get("chunk_index"),
            item.get("path"),
            item.get("text", ""),
        )

    def _detect_document_scope(self, question):
        """Detect explicitly referenced documents with exact token matching.

        Uses word-boundary-aware regex to avoid substring false positives
        (e.g., Tendernotice_1 matching Tendernotice_10).
        """
        question_lower = question.lower()
        matched_documents = []
        for pdf in self.pdf_paths:
            filename = pdf.name.lower()
            stem = pdf.stem.lower()
            # Exact match with word boundaries for filename or stem
            filename_escaped = re.escape(filename)
            stem_escaped = re.escape(stem)
            # Check for filename or stem as whole tokens
            if (re.search(rf'\b{filename_escaped}\b', question_lower) or
                re.search(rf'\b{stem_escaped}\b', question_lower)):
                matched_documents.append(pdf.name)
        return matched_documents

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
        return candidates[: RETRIEVAL_TOP_K * 3]

    

    def _dense_search(self, vector_store, query, k):
        """Convert query text into an embedding before FAISS search."""

        query_embedding = self.embedding_service.embed(query)

        return vector_store.search(
            query_embedding,
            k,
    )




    def _retrieve_global(self, question, k=RETRIEVAL_TOP_K):
        """Global retrieval across all documents."""
        dense_results = []
        keyword_results = []
        colbert_results = []
        sparse_results = []

        for variant in self._query_variants(question):
            # Dense
            dense_results.extend(self._dense_search(self.vector_store, variant, k))

            # Keyword
            if self.keyword_search:
                keyword_results.extend(self.keyword_search.search(variant, k))

            # ColBERT
            if self.colbert_search.enabled:
                colbert_results.extend(self.colbert_search.search(variant, k))

            # SPLADE
            if self.sparse_search.enabled:
                sparse_results.extend(self.sparse_search.search(variant, k))

        result_sets = {"dense": dense_results}
        if self.keyword_search:
            result_sets["keyword"] = keyword_results
        if self.colbert_search.enabled:
            result_sets["colbert"] = colbert_results
        if self.sparse_search.enabled:
            result_sets["sparse"] = sparse_results

        return self._fuse_results(result_sets), dense_results, keyword_results, colbert_results, sparse_results

    def _retrieve_document_scoped(self, question, document, k=RETRIEVAL_TOP_K):
        """Retrieval scoped to a single document."""
        dense_results = []
        keyword_results = []
        colbert_results = []
        sparse_results = []

        doc_vector_store = self.document_vector_stores.get(document)
        doc_keyword_search = self.document_keyword_searches.get(document)
        doc_colbert_search = self.document_colbert_searches.get(document)

        for variant in self._query_variants(question):
            # Dense
            if doc_vector_store:
                dense_results.extend(self._dense_search(doc_vector_store, variant, k))

            # Keyword
            if doc_keyword_search:
                keyword_results.extend(doc_keyword_search.search(variant, k))

            # ColBERT
            if doc_colbert_search and doc_colbert_search.enabled:
                colbert_results.extend(doc_colbert_search.search(variant, k))

            # SPLADE - not document-scoped currently, use global
            if self.sparse_search.enabled:
                # Filter sparse results to this document
                sparse_all = self.sparse_search.search(variant, k * 2)
                sparse_results.extend([r for r in sparse_all if r.get("document") == document])

        result_sets = {"dense": dense_results}
        if doc_keyword_search:
            result_sets["keyword"] = keyword_results
        if doc_colbert_search and doc_colbert_search.enabled:
            result_sets["colbert"] = colbert_results
        if self.sparse_search.enabled:
            result_sets["sparse"] = sparse_results

        return self._fuse_results(result_sets), dense_results, keyword_results, colbert_results, sparse_results

    # --------------------------------------------------------
    # QUERY ASPECT DECOMPOSITION
    # --------------------------------------------------------

    def _build_aspect_queries(self, question):
        q = question.strip()
        lower_q = q.lower()

        aspect_queries = []

        # ----------------------------------------------------
        # EMD / BID SECURITY
        # ----------------------------------------------------

        has_emd = (
            "emd" in lower_q
            or "earnest money" in lower_q
            or "bid security" in lower_q
        )

        if has_emd:

            # -----------------------------------------------
            # EMD VALIDITY
            # -----------------------------------------------

            if (
                "validity" in lower_q
                or "valid for" in lower_q
                or "valid period" in lower_q
                or "validity period" in lower_q
                or "from which date" in lower_q
                or "how long" in lower_q
            ):

                aspect_queries.append(
                    "What is the validity period of the "
                    "e-Bank Guarantee submitted as Earnest Money, "
                    "and from which date is that validity calculated?"
                )

            # -----------------------------------------------
            # EMD AMOUNT
            # -----------------------------------------------

            if (
                "amount" in lower_q
                or "emd amount" in lower_q
                or "bid security amount" in lower_q
            ):

                aspect_queries.append(
                    "What is the exact EMD or bid security amount "
                    "required in the tender?"
                )

            # -----------------------------------------------
            # EMD ACCEPTED FORMS
            # -----------------------------------------------

            if (
                "forms" in lower_q
                or "form" in lower_q
                or "accepted" in lower_q
                or "acceptable" in lower_q
            ):

                aspect_queries.append(
                    "What forms or instruments of EMD or bid security "
                    "are accepted in the tender?"
                )

            # -----------------------------------------------
            # GENERIC EMD QUESTION
            # -----------------------------------------------

            if not any(
                phrase in lower_q
                for phrase in [
                    "validity",
                    "valid for",
                    "valid period",
                    "validity period",
                    "from which date",
                    "how long",
                    "amount",
                    "fee",
                    "forms",
                    "form",
                    "accepted",
                    "acceptable",
                ]
            ):

                aspect_queries.append(
                    "What are the EMD or bid security "
                    "requirements, including amount and accepted forms?"
                )

        # ----------------------------------------------------
        # BID VALIDITY
        # ----------------------------------------------------

        if (
            "bid validity" in lower_q
            or "validity of bid" in lower_q
        ):

            aspect_queries.append(
                "What is the bid validity period, "
                "or for how many days is the tender kept open "
                "from the last day of opening the technical bids?"
            )

        # ----------------------------------------------------
        # TURNOVER
        # ----------------------------------------------------

        if (
            "turnover" in lower_q
            or "annual turnover" in lower_q
        ):

            aspect_queries.append(
                "What is the minimum annual turnover requirement "
                "and which financial years are considered?"
            )

        # ----------------------------------------------------
        # ELIGIBILITY / QUALIFICATION
        # ----------------------------------------------------

        if (
            "eligibility" in lower_q
            or "eligible" in lower_q
            or "qualification" in lower_q
            or "qualifying" in lower_q
        ):

            aspect_queries.append(
                "What are the bidder eligibility and "
                "qualification requirements?"
            )

        # ----------------------------------------------------
        # COMPLETION PERIOD
        # ----------------------------------------------------

        if (
            "completion period" in lower_q
            or "completion time" in lower_q
            or "period of completion" in lower_q
        ):

            aspect_queries.append(
                "What is the required completion period "
                "or completion time?"
            )

        # ----------------------------------------------------
        # FALLBACK
        # ----------------------------------------------------

        if not aspect_queries:
            return [q]

        return aspect_queries

    # --------------------------------------------------------
    # QUERY
    # --------------------------------------------------------

    def ask(self, question):
        question = question.strip()

        if not question:
            return None

        query_start = time.perf_counter()
        ram_before_query = get_ram_mb()

        print(
            f"\nRAM before query: "
            f"{ram_before_query:.2f} MB"
        )

        logger.info(
            "Multi-document query received | "
            f"Question={question}"
        )

        # ----------------------------------------------------
        # QUERY PLANNER
        # ----------------------------------------------------

        from .query_planner import plan_query

        query_plan = plan_query(question)

        logger.info(
            "Query plan generated | "
            f"intent={query_plan.intent} | "
            f"scope={query_plan.scope} | "
            f"operation={query_plan.operation} | "
            f"metric={query_plan.metric} | "
            f"explicit_documents={query_plan.explicit_documents} | "
            f"retrieval_variants={len(query_plan.retrieval_variants)}"
        )

        print(
            f"\n[QUERY PLAN] "
            f"intent={query_plan.intent} | "
            f"scope={query_plan.scope} | "
            f"operation={query_plan.operation} | "
            f"metric={query_plan.metric} | "
            f"explicit_documents={query_plan.explicit_documents} | "
            f"variants={len(query_plan.retrieval_variants)}"
        )

        # ----------------------------------------------------
        # DOCUMENT SCOPE
        # ----------------------------------------------------

        requested_documents = self._detect_document_scope(question)

        if requested_documents:
            print(
                "\nDocument scope: "
                + ", ".join(requested_documents)
            )
        else:
            print(
                "\nDocument scope: ALL DOCUMENTS"
            )

        # ----------------------------------------------------
        # QUERY ASPECTS
        # ----------------------------------------------------

        aspect_queries = self._build_aspect_queries(question)

        print(
            "\n--- Query Aspects ---"
        )

        for aspect in aspect_queries:
            print(
                f"- {aspect}"
            )

        # ----------------------------------------------------
        # RETRIEVAL QUERY EXPANSION
        # ----------------------------------------------------

        def _get_retrieval_queries(aspect_query, query_plan):
            """Build list of retrieval queries for an aspect."""
            queries = [aspect_query]  # canonical always first

            # Only expand for comparison/metric-driven questions
            if query_plan.operation in ("max", "min", "compare") and query_plan.metric:
                for variant in query_plan.retrieval_variants:
                    if variant != aspect_query and variant != question:
                        queries.append(variant)
                        if len(queries) >= 5:
                            break

            return queries

        aspect_retrieval_queries = {}
        for aspect_query in aspect_queries:
            aspect_retrieval_queries[aspect_query] = _get_retrieval_queries(aspect_query, query_plan)

        print("\n--- Retrieval Query Expansion ---")
        for aspect_query, queries in aspect_retrieval_queries.items():
            print(f"  Aspect: {aspect_query}")
            for i, q in enumerate(queries):
                label = "canonical" if i == 0 else f"variant {i}"
                print(f"    [{label}] {q}")

        # ----------------------------------------------------
        # ASPECT-AWARE RETRIEVAL + RERANKING
        # ----------------------------------------------------

        combined_results = []
        seen_result_keys = set()

        all_faiss_results = []
        all_keyword_results = []
        all_colbert_results = []
        all_sparse_results = []

        scoped_retrieval_k = max(RETRIEVAL_TOP_K, 20)

        if requested_documents:
            print(
                "\nUsing document-aware aspect "
                "retrieval + reranking..."
            )

            for aspect_query in aspect_queries:
                print(
                    f"\nRetrieving aspect: "
                    f"{aspect_query}"
                )

                retrieval_queries = aspect_retrieval_queries[aspect_query]

                for query_idx, retrieval_query in enumerate(retrieval_queries):
                    label = "canonical" if query_idx == 0 else f"variant {query_idx}"
                    print(
                        f"  Retrieval query [{label}]: {retrieval_query}"
                    )

                for document in requested_documents:
                    print(
                        f"  Document: {document}"
                    )

                    doc_all_semantic = []
                    doc_all_keyword = []
                    doc_all_colbert = []
                    doc_all_sparse = []

                    for retrieval_query in retrieval_queries:
                        # Dense
                        doc_store = self.document_vector_stores.get(document)
                        if doc_store:
                            semantic_results = self._dense_search(doc_store, retrieval_query, scoped_retrieval_k)
                            doc_all_semantic.extend(semantic_results)

                        # Keyword
                        doc_kw_search = self.document_keyword_searches.get(document)
                        if doc_kw_search:
                            keyword_results = doc_kw_search.search(retrieval_query, scoped_retrieval_k)
                            doc_all_keyword.extend(keyword_results)

                        # ColBERT
                        doc_colbert = self.document_colbert_searches.get(document)
                        if doc_colbert and doc_colbert.enabled:
                            colbert_results = doc_colbert.search(retrieval_query, scoped_retrieval_k)
                            doc_all_colbert.extend(colbert_results)

                        # SPLADE - filter to document
                        if self.sparse_search.enabled:
                            sparse_all = self.sparse_search.search(retrieval_query, scoped_retrieval_k * 2)
                            doc_sparse = [r for r in sparse_all if r.get("document") == document]
                            doc_all_sparse.extend(doc_sparse)

                    all_faiss_results.extend(doc_all_semantic)
                    all_keyword_results.extend(doc_all_keyword)
                    all_colbert_results.extend(doc_all_colbert)
                    all_sparse_results.extend(doc_all_sparse)

                    # Combine candidates for this document
                    doc_candidate_pool = []
                    doc_seen = set()

                    for item in (
                        doc_all_semantic
                        + doc_all_keyword
                        + doc_all_colbert
                        + doc_all_sparse
                    ):
                        key = self._item_key(item)
                        if key not in doc_seen:
                            doc_seen.add(key)
                            doc_candidate_pool.append(item)

                    print(
                        f"    Aspect candidates (total raw): "
                        f"{len(doc_all_semantic) + len(doc_all_keyword) + len(doc_all_colbert) + len(doc_all_sparse)}"
                    )
                    print(
                        f"    Aspect candidates (deduplicated): "
                        f"{len(doc_candidate_pool)}"
                    )

                    if not doc_candidate_pool:
                        print("    No candidates found.")
                        continue

                    # Rerank using CANONICAL aspect_query
                    doc_results = self.reranker.rerank(
                        aspect_query,
                        doc_candidate_pool,
                        min(RERANK_TOP_K, len(doc_candidate_pool)),
                    )

                    # Keep best evidence for this document + aspect
                    if doc_results:
                        item = dict(doc_results[0])
                        key = self._item_key(item)
                        if key not in seen_result_keys:
                            seen_result_keys.add(key)
                            item["aspect_query"] = aspect_query
                            combined_results.append(item)
                            print(
                                f"    Selected: "
                                f"{document} -> "
                                f"Page {item.get('page')} | "
                                f"Score: {item.get('rerank_score', 0):.4f}"
                            )

        else:
            print(
                "\nUsing global aspect "
                "retrieval + reranking..."
            )

            for aspect_query in aspect_queries:
                print(
                    f"\nRetrieving aspect: "
                    f"{aspect_query}"
                )

                retrieval_queries = aspect_retrieval_queries[aspect_query]

                aspect_all_semantic = []
                aspect_all_keyword = []
                aspect_all_colbert = []
                aspect_all_sparse = []

                for query_idx, retrieval_query in enumerate(retrieval_queries):
                    label = "canonical" if query_idx == 0 else f"variant {query_idx}"
                    print(
                        f"  Retrieval query [{label}]: {retrieval_query}"
                    )

                    # Dense
                    semantic_results = self._dense_search(self.vector_store, retrieval_query, scoped_retrieval_k)
                    aspect_all_semantic.extend(semantic_results)

                    # Keyword
                    if self.keyword_search:
                        keyword_results = self.keyword_search.search(retrieval_query, scoped_retrieval_k)
                        aspect_all_keyword.extend(keyword_results)

                    # ColBERT
                    if self.colbert_search.enabled:
                        colbert_results = self.colbert_search.search(retrieval_query, scoped_retrieval_k)
                        aspect_all_colbert.extend(colbert_results)

                    # SPLADE
                    if self.sparse_search.enabled:
                        sparse_results = self.sparse_search.search(retrieval_query, scoped_retrieval_k)
                        aspect_all_sparse.extend(sparse_results)

                all_faiss_results.extend(aspect_all_semantic)
                all_keyword_results.extend(aspect_all_keyword)
                all_colbert_results.extend(aspect_all_colbert)
                all_sparse_results.extend(aspect_all_sparse)

                # Combine global candidates
                candidate_pool = []
                candidate_seen = set()

                for item in (
                    aspect_all_semantic
                    + aspect_all_keyword
                    + aspect_all_colbert
                    + aspect_all_sparse
                ):
                    key = self._item_key(item)
                    if key not in candidate_seen:
                        candidate_seen.add(key)
                        candidate_pool.append(item)

                print(
                    f"    Global candidates (total raw): "
                    f"{len(aspect_all_semantic) + len(aspect_all_keyword) + len(aspect_all_colbert) + len(aspect_all_sparse)}"
                )
                print(
                    f"    Global candidates (deduplicated): "
                    f"{len(candidate_pool)}"
                )
                if candidate_pool:
                    unique_docs = set(item.get("document") for item in candidate_pool if item.get("document"))
                    print(
                        f"    Unique documents in pool: {len(unique_docs)} "
                        f"({', '.join(sorted(unique_docs))})"
                    )

                if not candidate_pool:
                    print("    No candidates found.")
                    continue

                # Comparison document coverage
                is_comparison_all_docs = (
                    query_plan.intent == "comparison"
                    and query_plan.scope == "all_documents"
                )

                if is_comparison_all_docs:
                    print(
                        "\n--- COMPARISON DOCUMENT COVERAGE ---"
                    )

                    candidates_by_doc = {}
                    for item in candidate_pool:
                        doc_name = item.get("document")
                        if doc_name:
                            candidates_by_doc.setdefault(doc_name, []).append(item)

                    loaded_docs = [pdf.name for pdf in self.pdf_paths]
                    expected_docs = len(loaded_docs)
                    represented_docs = list(candidates_by_doc.keys())
                    missing_docs = [d for d in loaded_docs if d not in candidates_by_doc]

                    print(f"Expected documents: {expected_docs}")
                    print(f"Documents represented by global retrieval: {len(represented_docs)}")
                    print(f"Missing documents before fallback: {missing_docs}")

                    fallback_docs_retrieved = []

                    for doc_name in loaded_docs:
                        doc_candidates = candidates_by_doc.get(doc_name, [])

                        if not doc_candidates:
                            print(f"  Fallback retrieval for missing document: {doc_name}")
                            fallback_docs_retrieved.append(doc_name)

                            fb_all_semantic = []
                            fb_all_keyword = []
                            fb_all_colbert = []
                            fb_all_sparse = []

                            for retrieval_query in retrieval_queries:
                                doc_store = self.document_vector_stores.get(doc_name)
                                if doc_store:
                                    fb_semantic = self._dense_search(doc_store, retrieval_query, scoped_retrieval_k)
                                    fb_all_semantic.extend(fb_semantic)

                                doc_kw_search = self.document_keyword_searches.get(doc_name)
                                if doc_kw_search:
                                    fb_keyword = doc_kw_search.search(retrieval_query, scoped_retrieval_k)
                                    fb_all_keyword.extend(fb_keyword)

                                doc_colbert = self.document_colbert_searches.get(doc_name)
                                if doc_colbert and doc_colbert.enabled:
                                    fb_colbert = doc_colbert.search(retrieval_query, scoped_retrieval_k)
                                    fb_all_colbert.extend(fb_colbert)

                                if self.sparse_search.enabled:
                                    fb_sparse_all = self.sparse_search.search(retrieval_query, scoped_retrieval_k * 2)
                                    fb_sparse = [r for r in fb_sparse_all if r.get("document") == doc_name]
                                    fb_all_sparse.extend(fb_sparse)

                            fb_seen = set()
                            fb_pool = []
                            for item in (
                                fb_all_semantic
                                + fb_all_keyword
                                + fb_all_colbert
                                + fb_all_sparse
                            ):
                                key = self._item_key(item)
                                if key not in fb_seen:
                                    fb_seen.add(key)
                                    fb_pool.append(item)

                            doc_candidates = fb_pool

                        # Rerank this document's candidates using CANONICAL aspect_query
                        if doc_candidates:
                            doc_results = self.reranker.rerank(
                                aspect_query,
                                doc_candidates,
                                min(2, len(doc_candidates)),
                            )

                            for result in doc_results[:2]:
                                item = dict(result)
                                key = self._item_key(item)
                                if key not in seen_result_keys:
                                    seen_result_keys.add(key)
                                    item["aspect_query"] = aspect_query
                                    combined_results.append(item)

                                    print(
                                        f"  Document: {doc_name} | "
                                        f"Page {item.get('page')} | "
                                        f"Score: {item.get('rerank_score', 0):.4f}"
                                    )

                    if fallback_docs_retrieved:
                        print(f"Fallback documents retrieved: {fallback_docs_retrieved}")

                    print(f"\nFinal comparison evidence:")
                    final_docs = set(item.get("document") for item in combined_results if item.get("document"))
                    print(f"  Document coverage: {len(final_docs)} / {expected_docs}")
                    print(f"  Final evidence items: {len(combined_results)}")
                    for item in combined_results:
                        doc = item.get("document")
                        pg = item.get("page")
                        sc = item.get("rerank_score", 0)
                        print(f"    {doc} | Page {pg} | Score: {sc:.4f}")

                else:
                    # Global rerank (normal behavior)
                    aspect_results = self.reranker.rerank(
                        aspect_query,
                        candidate_pool,
                        min(RERANK_TOP_K, len(candidate_pool)),
                    )

                    for result in aspect_results[:2]:
                        item = dict(result)
                        key = self._item_key(item)
                        if key not in seen_result_keys:
                            seen_result_keys.add(key)
                            item["aspect_query"] = aspect_query
                            combined_results.append(item)

        # ----------------------------------------------------
        # FINAL EVIDENCE
        # ----------------------------------------------------

        reranked_results = combined_results

        print(
            "\n--- Aspect-Aware Results ---"
        )

        if not reranked_results:
            print("No evidence selected.")

        for index, item in enumerate(
            reranked_results,
            start=1,
        ):
            print(
                f"\n{index}. "
                f"{item.get('document')} | "
                f"Page {item.get('page')} | "
                f"Score: "
                f"{item.get('rerank_score', 0):.4f}"
            )
            print(
                f"Aspect: "
                f"{item.get('aspect_query', '')}"
            )
            print(
                item.get(
                    "text",
                    ""
                )[:180]
            )

        # ----------------------------------------------------
        # GENERATE
        # ----------------------------------------------------

        print(
            "\nGenerating final answer..."
        )

        llm_start = time.perf_counter()

        answer = self.generator.generate(question, reranked_results)

        llm_time = time.perf_counter() - llm_start
        total_time = time.perf_counter() - query_start
        ram_after_query = get_ram_mb()

        print(
            f"RAM after query: "
            f"{ram_after_query:.2f} MB"
        )
        print(
            f"RAM change during query: "
            f"{ram_after_query - ram_before_query:+.2f} MB"
        )

        print("\n" + "=" * 70)
        print("FINAL MULTI-DOCUMENT RAG ANSWER")
        print("=" * 70)

        print(answer)

        print("\n" + "-" * 70)
        print(f"LLM time   : {llm_time:.2f} sec")
        print(f"Total query: {total_time:.2f} sec")
        print("-" * 70)

        logger.info(
            "Multi-document query completed | "
            f"LLMTime={llm_time:.2f}s | "
            f"TotalTime={total_time:.2f}s"
        )

        return {
            "answer": answer,
            "candidate_count": len(reranked_results),
            "reranked_results": reranked_results,
            "faiss_results": all_faiss_results,
            "bm25_results": all_keyword_results,
            "colbert_results": all_colbert_results,
            "splade_results": all_sparse_results,
        }


# ============================================================
# MAIN
# ============================================================

def get_test_pdfs():
    test_dir = Path("test_tenders")
    pdfs = []
    for pdf in test_dir.glob("*.pdf"):
        name = pdf.name
        match = re.fullmatch(
            r"Tendernotice_(\d+)\.pdf",
            name,
            re.IGNORECASE,
        )
        if match:
            number = int(match.group(1))
            if 1 <= number <= 13:
                pdfs.append(pdf)

    def sort_key(path):
        number = int(re.search(r"(\d+)", path.stem).group(1))
        return (0, number)

    return sorted(pdfs, key=sort_key)


def main():
    pdfs = get_test_pdfs()

    if not pdfs:
        raise RuntimeError("No test tender PDFs found.")

    print("\nDocuments selected for multi-document test:")
    for index, pdf in enumerate(pdfs, start=1):
        print(f"{index:2d}. {pdf.name}")

    rag = MultiDocumentPipeline(pdfs)

    print("\nAsk a question across all documents.")
    print("Type 'exit' to quit.")

    while True:
        question = input("\nMulti-document question: ")
        if question.lower().strip() == "exit":
            break
        if not question.strip():
            print("Please enter a non-empty question.")
            continue
        try:
            rag.ask(question)
        except Exception:
            logger.exception("Multi-document query failed")
            print("\nQuery failed. Check the log for details.")


if __name__ == "__main__":
    main()