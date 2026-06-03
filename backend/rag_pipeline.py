"""
RAG Pipeline Module
───────────────────
Orchestrates the full Retrieval-Augmented Generation pipeline:

  1. Embed the user's query
  2. Retrieve the most relevant document chunks from FAISS
  3. Build a prompt with the retrieved context
  4. Send the prompt to GPT-4o-mini for answer generation

This is the core "brain" of the chatbot.
"""

from openai import OpenAI
from backend.config import OPENAI_API_KEY, OPENAI_MODEL, EMBEDDING_MODEL, TOP_K_RESULTS
from backend.vector_store import vector_store

client = OpenAI(api_key=OPENAI_API_KEY)

# ── System prompt instructs the LLM on how to behave ─────────────
SYSTEM_PROMPT = """You are a helpful assistant that answers questions based ONLY on the provided context.

Rules:
1. Only use information from the provided context to answer questions.
2. If the context does not contain enough information to answer, say: "I don't have enough information in the uploaded documents to answer this question."
3. Always be accurate and cite which part of the context your answer is based on.
4. Be concise but thorough in your answers.
5. If the question is a greeting or general conversation, respond naturally but remind the user to upload documents for document-based Q&A."""


def get_query_embedding(query: str) -> list[float]:
    """Generate an embedding vector for the user's query."""
    response = client.embeddings.create(
        input=[query],
        model=EMBEDDING_MODEL,
    )
    return response.data[0].embedding


def retrieve_context(query: str) -> list[dict]:
    """
    Retrieve the top-K most relevant document chunks for the query.

    Returns:
        List of dicts with keys: chunk, source, score.
    """
    query_embedding = get_query_embedding(query)
    results = vector_store.search(query_embedding, top_k=TOP_K_RESULTS)
    return results


def generate_answer(query: str, context_chunks: list[dict]) -> str:
    """
    Generate an answer using GPT-4o-mini, grounded in the retrieved context.

    Args:
        query:          The user's question.
        context_chunks: Retrieved chunks from the vector store.

    Returns:
        The generated answer string.
    """
    # Build the context block
    if not context_chunks:
        context_text = "No documents have been uploaded yet. Please upload a document first."
    else:
        context_parts = []
        for i, chunk in enumerate(context_chunks, 1):
            context_parts.append(
                f"--- Chunk {i} (Source: {chunk['source']}) ---\n{chunk['chunk']}"
            )
        context_text = "\n\n".join(context_parts)

    # Compose the user message with context + question
    user_message = f"""Context from uploaded documents:
{context_text}

User Question: {query}

Please answer the question based ONLY on the context provided above."""

    # Call the LLM
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_message},
        ],
        temperature=0.3,       # Low temperature for factual answers
        max_tokens=1024,
    )

    return response.choices[0].message.content


def rag_query(query: str) -> dict:
    """
    Full RAG pipeline: retrieve → generate.

    Returns:
        {
            "query":    the original question,
            "context":  list of retrieved chunks,
            "answer":   the generated answer,
        }
    """
    context_chunks = retrieve_context(query)
    answer = generate_answer(query, context_chunks)
    return {
        "query": query,
        "context": context_chunks,
        "answer": answer,
    }
