"""
Document Chunking Module
────────────────────────
Splits large documents into smaller, overlapping chunks that can be
embedded independently. Overlapping ensures that context at chunk
boundaries is not lost.

Technique:  Recursive Character Text Splitting (LangChain)
"""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from backend.config import CHUNK_SIZE, CHUNK_OVERLAP


def chunk_text(text: str) -> list[str]:
    """
    Split a document's text into overlapping chunks.

    The RecursiveCharacterTextSplitter tries to split on natural
    boundaries (paragraphs → sentences → words) before falling back
    to a hard character limit.

    Args:
        text: The full document text.

    Returns:
        A list of text chunks.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_text(text)
    return chunks
