"""ColBERT retrieval disabled.

The previous implementation depended on Qdrant Cloud multivector
inference. It has been disabled and is not imported or executed.
"""

from __future__ import annotations


class ColBERTSearch:
    """Inactive compatibility interface for the old ColBERT integration."""

    def __init__(self, items=None):
        self.enabled = False
        self.client = None
        self.items = []
        self.collection_name = None

    def build(self):
        return None

    def search(self, query, k=5):
        return []

    def count(self):
        return 0


# QDRANT COLBERT IMPLEMENTATION DISABLED.
# No qdrant_client import, client initialization, cloud inference,
# multivector indexing, remote search, or network communication.
