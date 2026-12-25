# RAG Optimization Summary

## Changes Made

### 1. **Config-Driven Retrieval Method Selection** (`config.yaml`)
Added options to enable/disable retrieval methods based on available RAM:
- `dense_retrieval_backend`: `"local"` (FAISS) or `"cloud"` (Qdrant Cloud Inference)
- `enable_sparse_retrieval`: Toggle SPLADE (~500MB RAM)
- `colbert_retrieval_backend`: `"disabled"`, `"local"`, or `"cloud"`
- `enable_keyword_retrieval`: Toggle BM25 (lightweight)
- Memory optimizations: FAISS quantization (IVFPQ), lazy model loading, clear embeddings after indexing

### 2. **Pluggable Vector Store** (`app/vector_store.py`)
- Supports both local FAISS and Qdrant Cloud Inference
- **Local FAISS with IVFPQ quantization**: 8-bit quantization reduces memory by ~4x for large indexes
- **Cloud backend**: No local embedding model needed - Qdrant generates embeddings server-side

### 3. **Optional SPLADE** (`app/sparse_search.py`)
- Can be fully disabled via `enable_sparse_retrieval: false`
- Saves ~500MB RAM when disabled
- Returns empty results gracefully when disabled

### 4. **Cloud ColBERT** (`app/colbert_search.py`)
- Only runs when `colbert_retrieval_backend: "cloud"` and Qdrant credentials provided
- No local ColBERT model loaded
- Multivector late-interaction search in Qdrant Cloud

### 5. **Lazy Model Loading** (`app/embeddings.py`)
- Embedding model loads on first use, not at startup
- `clear_model()` method to free memory between operations
- Configurable via `lazy_load_models: true`

### 6. **Memory-Efficient Pipeline** (`app/pipeline.py`)
- Dynamic retriever initialization based on config
- RRF fusion only includes enabled retrievers
- Clear embeddings from items after FAISS indexing (configurable)
- Backward-compatible API response format

### 7. **Multi-Document Pipeline** (`app/multi_doc_retrieval.py`)
- Per-document Qdrant collections for document-scoped retrieval
- Global indexes for cross-document queries
- Document-aware retrieval for explicit document references
- Comparison queries automatically ensure coverage across all documents
- Falls back to global SPLADE (no per-document SPLADE to save memory)

### 8. **Updated Requirements** (`requirements.txt`)
- Added `qdrant-client` for cloud backends
- Pinned versions for stability
- Added `psutil` for memory monitoring

### 9. **Environment Template** (`.env.example`)
- Documents required secrets: `HF_TOKEN`, `QDRANT_URL`, `QDRANT_API_KEY`

---

## RAM Usage Comparison

| Configuration | Estimated RAM (models + indexes) |
|---------------|-----------------------------------|
| **Full local** (FAISS + SPLADE + ColBERT local + BM25 + reranker + embedding) | ~3-4 GB |
| **Laptop optimized** (FAISS quantized + BM25 only, SPLADE/ColBERT disabled) | ~800 MB - 1.2 GB |
| **Cloud-optimized** (Qdrant Cloud dense + ColBERT, no local models) | ~400-600 MB |

---

## For Your Laptop (Low RAM)

```yaml
# config.yaml - Laptop optimized
dense_retrieval_backend: "local"
faiss_quantize: true
enable_sparse_retrieval: false
colbert_retrieval_backend: "disabled"
enable_keyword_retrieval: true
lazy_load_models: true
clear_embeddings_after_index: true
```

This uses only:
- FAISS (quantized IVFPQ) - dense retrieval
- BM25 - keyword retrieval
- Cross-encoder reranker - lightweight
- Embedding model (lazy loaded) - for queries only
- LLM via API (no local model)

---

## For Production Server (Good Specs)

```yaml
# config.yaml - Server optimized
dense_retrieval_backend: "cloud"        # Qdrant Cloud Inference
enable_sparse_retrieval: true           # Local SPLADE
colbert_retrieval_backend: "cloud"      # Qdrant Cloud ColBERT
enable_keyword_retrieval: true          # BM25
faiss_quantize: false                   # Not needed with cloud
lazy_load_models: false                 # Pre-load for latency
clear_embeddings_after_index: false     # Keep for debugging
```

Requires in `.env`:
```
QDRANT_URL=https://your-cluster.qdrant.cloud
QDRANT_API_KEY=your-api-key
```

---

## Key Files Modified

| File | Purpose |
|------|---------|
| `config.yaml` | All retrieval/memory settings |
| `app/config.py` | Validated config loading |
| `app/vector_store.py` | Pluggable FAISS/Qdrant backend |
| `app/sparse_search.py` | Optional SPLADE |
| `app/colbert_search.py` | Cloud ColBERT |
| `app/embeddings.py` | Lazy loading embeddings |
| `app/pipeline.py` | Single-doc pipeline with dynamic retrievers |
| `app/multi_doc_retrieval.py` | Multi-doc pipeline with per-doc indexes |
| `api.py` | FastAPI endpoints (unchanged interface) |
| `requirements.txt` | Updated dependencies |
| `.env.example` | Documented secrets |

---

## Backward Compatibility

- All existing API endpoints work unchanged
- Response format maintained (`faiss_results`, `bm25_results`, `splade_results`, `colbert_results`)
- Cache format compatible (config fingerprint includes new settings)
- Frontend requires no changes

---

## Testing

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. For laptop testing (local only)
# config.yaml already has laptop-optimized defaults

# 3. Run backend
python main.py

# 4. Or test single pipeline directly
python -c "
from app.pipeline import RAGPipeline
rag = RAGPipeline('test_tenders/Tendernotice_1.pdf')
print(rag.ask('What is the EMD amount?'))
"
```

---

## What Was NOT Changed

- Frontend (React) - works as-is
- Generator/LLM prompting - unchanged
- Reranker - unchanged
- Parser/Chunker - unchanged
- Cache system - compatible
- Query planner - unchanged
- API contracts - identical