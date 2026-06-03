"""
Vector Store Module (FAISS)
───────────────────────────
Manages the FAISS index that stores document embeddings and enables
fast approximate nearest-neighbour search.

FAISS (Facebook AI Similarity Search) is an open-source library for
efficient similarity search and clustering of dense vectors.
"""

import os
import json
import numpy as np
import faiss

from backend.config import VECTOR_STORE_DIR

# Paths for persisting the index and associated metadata
INDEX_PATH = os.path.join(VECTOR_STORE_DIR, "faiss.index")
METADATA_PATH = os.path.join(VECTOR_STORE_DIR, "metadata.json")


class FAISSVectorStore:
    """Wrapper around a FAISS flat (exact) L2 index with chunk metadata."""

    def __init__(self):
        self.index: faiss.IndexFlatL2 | None = None
        self.chunks: list[str] = []         # original text chunks
        self.sources: list[str] = []        # source file name per chunk

    # ── Build / Update ────────────────────────────────────────────

    def add_documents(
        self,
        embeddings: list[list[float]],
        chunks: list[str],
        source: str,
    ) -> None:
        """
        Add new document chunks and their embeddings to the store.

        If the index doesn't exist yet, it is created with the
        dimensionality of the first embedding vector.
        """
        vectors = np.array(embeddings, dtype="float32")
        dim = vectors.shape[1]

        if self.index is None:
            self.index = faiss.IndexFlatL2(dim)

        self.index.add(vectors)
        self.chunks.extend(chunks)
        self.sources.extend([source] * len(chunks))

    # ── Search ────────────────────────────────────────────────────

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 4,
    ) -> list[dict]:
        """
        Find the top-k most similar chunks to the query embedding.

        Returns:
            A list of dicts with keys: chunk, source, score.
        """
        if self.index is None or self.index.ntotal == 0:
            return []

        query_vec = np.array([query_embedding], dtype="float32")
        distances, indices = self.index.search(query_vec, top_k)

        results = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx == -1:
                continue
            results.append({
                "chunk": self.chunks[idx],
                "source": self.sources[idx],
                "score": float(dist),
            })
        return results

    # ── Persistence ───────────────────────────────────────────────

    def save(self) -> None:
        """Persist the FAISS index and metadata to disk."""
        if self.index is not None:
            faiss.write_index(self.index, INDEX_PATH)
        with open(METADATA_PATH, "w", encoding="utf-8") as f:
            json.dump({"chunks": self.chunks, "sources": self.sources}, f)

    def load(self) -> bool:
        """
        Load a previously saved index from disk.

        Returns:
            True if an index was found and loaded, False otherwise.
        """
        if os.path.exists(INDEX_PATH) and os.path.exists(METADATA_PATH):
            self.index = faiss.read_index(INDEX_PATH)
            with open(METADATA_PATH, "r", encoding="utf-8") as f:
                meta = json.load(f)
            self.chunks = meta["chunks"]
            self.sources = meta["sources"]
            return True
        return False

    def clear(self) -> None:
        """Remove the index and metadata files from disk."""
        self.index = None
        self.chunks = []
        self.sources = []
        for path in (INDEX_PATH, METADATA_PATH):
            if os.path.exists(path):
                os.remove(path)


# ── Module-level singleton ────────────────────────────────────────────
vector_store = FAISSVectorStore()
vector_store.load()  # Try to load any previously saved index on startup
