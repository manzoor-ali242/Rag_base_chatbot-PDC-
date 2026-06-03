"""
Configuration module for the RAG Chatbot.
Loads environment variables and defines project-wide settings.
"""

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ─── OpenAI Configuration ───────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL: str = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL: str = "text-embedding-3-small"  # Cost-effective embedding model

# ─── Chunking Configuration ─────────────────────────────────────────
CHUNK_SIZE: int = 1000        # Number of characters per chunk
CHUNK_OVERLAP: int = 200      # Overlap between consecutive chunks

# ─── Retrieval Configuration ────────────────────────────────────────
TOP_K_RESULTS: int = 4        # Number of relevant chunks to retrieve

# ─── File / Path Configuration ──────────────────────────────────────
UPLOAD_DIR: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "uploaded_docs")
VECTOR_STORE_DIR: str = os.path.join(os.path.dirname(os.path.dirname(__file__)), "vector_store")

# Create directories if they don't exist
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(VECTOR_STORE_DIR, exist_ok=True)
