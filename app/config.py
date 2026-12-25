"""Validated application configuration.

All values are read once at import time so invalid deployment configuration
fails before a document is processed or a cache is written.
"""

from pathlib import Path
import os

import yaml
from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = PROJECT_ROOT / "config.yaml"
ENV_FILE = PROJECT_ROOT / ".env"
DATA_DIR = PROJECT_ROOT / "data"

load_dotenv(ENV_FILE)

if not CONFIG_FILE.is_file():
    raise FileNotFoundError(f"Configuration file not found: {CONFIG_FILE}")

with CONFIG_FILE.open("r", encoding="utf-8") as file:
    CONFIG = yaml.safe_load(file)

if not isinstance(CONFIG, dict):
    raise ValueError("config.yaml must contain a YAML mapping.")


def _string_setting(name, default, *, choices=None):
    value = str(CONFIG.get(name, default)).strip()

    if not value:
        raise ValueError(f"{name} cannot be empty.")

    if choices is not None and value.lower() not in choices:
        supported = ", ".join(sorted(choices))
        raise ValueError(
            f"Unsupported {name} '{value}'. Supported values: {supported}"
        )

    return value


def _integer_setting(name, default, *, minimum=1):
    try:
        value = int(CONFIG.get(name, default))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer.") from exc

    if value < minimum:
        comparison = "non-negative" if minimum == 0 else f"at least {minimum}"
        raise ValueError(f"{name} must be {comparison}.")

    return value


def _boolean_setting(name, default):
    value = CONFIG.get(name, default)
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "on"}
    return bool(value)


# Parsing and chunking
PARSER = _string_setting(
    "parser",
    "docling",
    choices={"docling", "pymupdf"},
).lower()

CHUNK_SIZE = _integer_setting("chunk_size", 900)
CHUNK_OVERLAP = _integer_setting(
    "chunk_overlap",
    180,
    minimum=0,
)

if CHUNK_OVERLAP >= CHUNK_SIZE:
    raise ValueError("chunk_overlap must be smaller than chunk_size.")


# Dense and sparse embedding models
EMBEDDING_MODEL = _string_setting(
    "embedding_model",
    "sentence-transformers/all-MiniLM-L6-v2",
)

EMBEDDING_DIMENSION = _integer_setting(
    "embedding_dimension",
    384,
)

EMBEDDING_BATCH_SIZE = _integer_setting(
    "embedding_batch_size",
    32,
)

SPARSE_MODEL = _string_setting(
    "sparse_model",
    "ibm-granite/granite-embedding-30m-sparse",
)

SPARSE_DOCUMENT_MAX_ACTIVE_DIMS = _integer_setting(
    "sparse_document_max_active_dims",
    192,
)

SPARSE_QUERY_MAX_ACTIVE_DIMS = _integer_setting(
    "sparse_query_max_active_dims",
    50,
)

SPARSE_BATCH_SIZE = _integer_setting(
    "sparse_batch_size",
    16,
)


# Retrieval method selection
DENSE_RETRIEVAL_BACKEND = _string_setting(
    "dense_retrieval_backend",
    "local",
    choices={"local", "cloud"},
).lower()

ENABLE_SPARSE_RETRIEVAL = _boolean_setting("enable_sparse_retrieval", True)

COLBERT_RETRIEVAL_BACKEND = _string_setting(
    "colbert_retrieval_backend",
    "disabled",
    choices={"disabled", "local", "cloud"},
).lower()

ENABLE_KEYWORD_RETRIEVAL = _boolean_setting("enable_keyword_retrieval", True)


# Retrieval and context construction
RETRIEVAL_TOP_K = _integer_setting(
    "retrieval_top_k",
    20,
)

RERANK_TOP_K = _integer_setting(
    "rerank_top_k",
    8,
)

if RERANK_TOP_K > RETRIEVAL_TOP_K * 3:
    raise ValueError(
        "rerank_top_k cannot exceed three times retrieval_top_k, "
        "the maximum hybrid candidate pool size."
    )

RRF_K = _integer_setting(
    "rrf_k",
    60,
)

CONTEXT_MAX_CHARS = _integer_setting(
    "context_max_chars",
    16000,
)


# Model and request limits
RERANKER_MODEL = _string_setting(
    "reranker_model",
    "cross-encoder/ms-marco-MiniLM-L-6-v2",
)

LLM_PROVIDER = _string_setting(
    "llm_provider",
    "llamacpp",
    choices={"llamacpp", "openai", "custom"},
).lower()

LLM_MODEL = os.getenv(
    "LLM_MODEL",
    os.getenv("QWEN_MODEL", _string_setting("llm_model", "gpt-4o-mini")),
).strip()

QWEN_BASE_URL = os.getenv("QWEN_BASE_URL", "").strip().rstrip("/")
QWEN_API_KEY = os.getenv("QWEN_API_KEY", os.getenv("LLM_API_KEY", "")).strip()

LLM_MAX_TOKENS = _integer_setting(
    "llm_max_tokens",
    2048,
)

try:
    LLM_TEMPERATURE = float(CONFIG.get("llm_temperature", 0.2))
except (TypeError, ValueError) as exc:
    raise ValueError("llm_temperature must be a number.") from exc

if not 0.0 <= LLM_TEMPERATURE <= 2.0:
    raise ValueError("llm_temperature must be between 0.0 and 2.0.")

if not QWEN_API_KEY:
    raise ValueError(
        "LLM API Key / QWEN_API_KEY not found. Set it in .env."
    )

MAX_UPLOAD_MB = _integer_setting(
    "max_upload_mb",
    50,
)

MAX_QUESTION_CHARS = _integer_setting(
    "max_question_chars",
    4000,
)


# Memory optimizations
FAISS_QUANTIZE = _boolean_setting("faiss_quantize", True)
FAISS_NLIST = _integer_setting("faiss_nlist", 100)
FAISS_M = _integer_setting("faiss_m", 8)
FAISS_NBITS = _integer_setting("faiss_nbits", 8)

LAZY_LOAD_MODELS = _boolean_setting("lazy_load_models", True)
CLEAR_EMBEDDINGS_AFTER_INDEX = _boolean_setting(
    "clear_embeddings_after_index", True
)
