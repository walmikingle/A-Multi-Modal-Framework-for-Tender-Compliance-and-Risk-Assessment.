import hashlib
import json
import os
import pickle
from pathlib import Path
from .cache_fingerprint import create_config_fingerprint


CACHE_VERSION = "8.0"


class DocumentCache:

    def __init__(self, cache_dir):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def get_file_hash(self, file_path):
        """Return the SHA-256 hash of a file."""
        sha256 = hashlib.sha256()

        with open(file_path, "rb") as file:
            while True:
                chunk = file.read(1024 * 1024)

                if not chunk:
                    break

                sha256.update(chunk)

        return sha256.hexdigest()

    def get_cache_path(self, pdf_path):
        """Return the cache directory for a PDF."""
        file_hash = self.get_file_hash(pdf_path)
        return self.cache_dir / file_hash

    def exists(
        self,
        pdf_path,
        parser=None,
        config_fingerprint=None,
    ):
        """
        Check whether reusable parsed document items exist.

        FAISS and SPLADE files are deliberately not required here.
        Missing or invalid indexes can be rebuilt from items.pkl
        without parsing the PDF again.
        """
        cache_path = self.get_cache_path(pdf_path)

        required_files = [
            "metadata.json",
            "items.pkl",
        ]

        if not all(
            (cache_path / filename).is_file()
            for filename in required_files
        ):
            return False

        metadata_path = cache_path / "metadata.json"

        try:
            with open(metadata_path, "r", encoding="utf-8") as file:
                metadata = json.load(file)

        except (OSError, json.JSONDecodeError):
            return False

        if metadata.get("cache_version") != CACHE_VERSION:
            return False

        current_pdf_hash = self.get_file_hash(pdf_path)

        if metadata.get("pdf_hash") != current_pdf_hash:
            return False

        if (
            parser is not None
            and metadata.get("parser") != parser
        ):
            return False

        if (
            config_fingerprint is not None
            and metadata.get("config_fingerprint") != config_fingerprint
        ):
            return False

        return True

    @staticmethod
    def _atomic_pickle_save(data, path):
        """Write a pickle to a temporary file and atomically replace it."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        temp_path = path.with_name(path.name + ".tmp")

        try:
            with open(temp_path, "wb") as file:
                pickle.dump(data, file, protocol=pickle.HIGHEST_PROTOCOL)

            os.replace(temp_path, path)

        finally:
            if temp_path.exists():
                temp_path.unlink()

    def save_items(self, pdf_path, items):
        """Save processed document items."""
        cache_path = self.get_cache_path(pdf_path)
        cache_path.mkdir(parents=True, exist_ok=True)

        self._atomic_pickle_save(
            items,
            cache_path / "items.pkl",
        )

    def load_items(self, pdf_path):
        """Load processed document items."""
        cache_path = self.get_cache_path(pdf_path)

        with open(cache_path / "items.pkl", "rb") as file:
            return pickle.load(file)

    def save_sparse_embeddings(self, pdf_path, embeddings):
        """Save SPLADE document embeddings."""
        cache_path = self.get_cache_path(pdf_path)
        cache_path.mkdir(parents=True, exist_ok=True)

        self._atomic_pickle_save(
            embeddings,
            cache_path / "sparse_embeddings.pkl",
        )

    def load_sparse_embeddings(self, pdf_path):
        """Load cached SPLADE document embeddings."""
        cache_path = self.get_cache_path(pdf_path)

        with open(cache_path / "sparse_embeddings.pkl", "rb") as file:
            return pickle.load(file)

    def save_metadata(
        self,
        pdf_path,
        item_count,
        parser=None,
        config_fingerprint=None,
    ):
        """Save metadata after all cache artifacts are ready."""
        cache_path = self.get_cache_path(pdf_path)
        cache_path.mkdir(parents=True, exist_ok=True)

        metadata = {
            "cache_version": CACHE_VERSION,
            "pdf_hash": self.get_file_hash(pdf_path),
            "pdf_name": Path(pdf_path).name,
            "item_count": item_count,
            "parser": parser,
            "config_fingerprint": config_fingerprint,
        }

        metadata_path = cache_path / "metadata.json"
        temp_path = cache_path / "metadata.json.tmp"

        try:
            with open(temp_path, "w", encoding="utf-8") as file:
                json.dump(metadata, file, indent=4)

            os.replace(temp_path, metadata_path)

        finally:
            if temp_path.exists():
                temp_path.unlink()