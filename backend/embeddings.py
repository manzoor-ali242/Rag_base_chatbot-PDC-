"""
Embedding Generation Module
────────────────────────────
Converts text chunks into numerical vectors (embeddings) using
OpenAI's text-embedding-3-small model.

These embeddings capture the *semantic meaning* of each chunk so
that similar content can be found via vector similarity search.
"""

from openai import OpenAI
from backend.config import OPENAI_API_KEY, EMBEDDING_MODEL

# Initialise the OpenAI client once (reused across calls)
client = OpenAI(api_key=OPENAI_API_KEY)


def generate_embeddings(text_chunks: list[str]) -> list[list[float]]:
    """
    Generate embedding vectors for a list of text chunks.

    Args:
        text_chunks: List of text strings to embed.

    Returns:
        A list of embedding vectors (each vector is a list of floats).
    """
    embeddings: list[list[float]] = []

    # Process in batches of 100 to stay within API limits
    batch_size = 100
    for i in range(0, len(text_chunks), batch_size):
        batch = text_chunks[i : i + batch_size]
        response = client.embeddings.create(
            input=batch,
            model=EMBEDDING_MODEL,
        )
        for item in response.data:
            embeddings.append(item.embedding)

    return embeddings
