"""
Document Loader Module
──────────────────────
Handles reading PDF and TXT files and extracting their raw text content.
"""

import os
from PyPDF2 import PdfReader


def load_pdf(file_path: str) -> str:
    """
    Extract text from a PDF file.

    Args:
        file_path: Absolute path to the PDF file.

    Returns:
        A single string containing all text from every page.
    """
    reader = PdfReader(file_path)
    text_parts: list[str] = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)
    return "\n".join(text_parts)


def load_txt(file_path: str) -> str:
    """
    Read the full content of a plain-text file.

    Args:
        file_path: Absolute path to the .txt file.

    Returns:
        The file content as a string.
    """
    with open(file_path, "r", encoding="utf-8") as f:
        return f.read()


def load_document(file_path: str) -> str:
    """
    Dispatch to the correct loader based on file extension.

    Supported formats: .pdf, .txt

    Args:
        file_path: Path to the document.

    Returns:
        Extracted text content.

    Raises:
        ValueError: If the file type is not supported.
    """
    ext = os.path.splitext(file_path)[1].lower()
    if ext == ".pdf":
        return load_pdf(file_path)
    elif ext == ".txt":
        return load_txt(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}. Please upload a .pdf or .txt file.")
