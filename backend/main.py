"""
FastAPI Backend Server
──────────────────────
Exposes REST API endpoints for:
  • Uploading documents  (POST /upload)
  • Asking questions     (POST /query)
  • Listing documents    (GET  /documents)
  • Clearing the store   (POST /clear)
  • Health check         (GET  /health)
"""

import os
import shutil

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from backend.config import UPLOAD_DIR
from backend.document_loader import load_document
from backend.chunker import chunk_text
from backend.embeddings import generate_embeddings
from backend.vector_store import vector_store
from backend.rag_pipeline import rag_query

# ─── App Initialisation ─────────────────────────────────────────────
app = FastAPI(
    title="RAG Chatbot API",
    description="Retrieval-Augmented Generation chatbot backend",
    version="1.0.0",
)

# Allow Streamlit (or any frontend) to call the API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── Request / Response Schemas ──────────────────────────────────────
class QueryRequest(BaseModel):
    question: str


class QueryResponse(BaseModel):
    query: str
    context: list[dict]
    answer: str


class UploadResponse(BaseModel):
    filename: str
    chunks_created: int
    message: str


# ─── Endpoints ───────────────────────────────────────────────────────

@app.get("/health")
async def health_check():
    """Simple health check to verify the API is running."""
    return {
        "status": "healthy",
        "documents_indexed": len(vector_store.chunks),
    }


@app.post("/upload", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF or TXT document.

    Pipeline: save file → extract text → chunk → embed → store in FAISS.
    """
    # Validate file type
    if not file.filename:
        raise HTTPException(status_code=400, detail="No file provided.")

    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in (".pdf", ".txt"):
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported file type '{ext}'. Only .pdf and .txt are allowed.",
        )

    # Save the uploaded file to disk
    file_path = os.path.join(UPLOAD_DIR, file.filename)
    with open(file_path, "wb") as f:
        shutil.copyfileobj(file.file, f)

    try:
        # Step 1: Extract text
        text = load_document(file_path)
        if not text.strip():
            raise HTTPException(status_code=400, detail="The uploaded document is empty.")

        # Step 2: Chunk the text
        chunks = chunk_text(text)

        # Step 3: Generate embeddings
        embeddings = generate_embeddings(chunks)

        # Step 4: Store in FAISS
        vector_store.add_documents(embeddings, chunks, source=file.filename)
        vector_store.save()

        return UploadResponse(
            filename=file.filename,
            chunks_created=len(chunks),
            message=f"Successfully processed '{file.filename}' into {len(chunks)} chunks.",
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/query", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Ask a question. The RAG pipeline retrieves relevant context
    and generates an answer grounded in your uploaded documents.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = rag_query(request.question)
        return QueryResponse(**result)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/documents")
async def list_documents():
    """List all uploaded documents."""
    files = []
    if os.path.exists(UPLOAD_DIR):
        files = os.listdir(UPLOAD_DIR)
    return {
        "documents": files,
        "total_chunks_indexed": len(vector_store.chunks),
    }


@app.post("/clear")
async def clear_store():
    """Delete all indexed data and uploaded files."""
    vector_store.clear()

    # Remove uploaded files
    if os.path.exists(UPLOAD_DIR):
        for f in os.listdir(UPLOAD_DIR):
            os.remove(os.path.join(UPLOAD_DIR, f))

    return {"message": "All documents and embeddings have been cleared."}
