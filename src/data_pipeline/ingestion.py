"""
ingestion.py - Load and clean documents.

Two modes:
  load_from_uploads(file_list)  ← list of (filename, bytes)  [Streamlit / CLI file args]
  load_documents(directory)     ← scan a folder              [legacy / default CLI]
"""

import io
import re
import logging
from pathlib import Path
from typing import List, Tuple

from langchain.schema import Document

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx"}


# ── Extractors ────────────────────────────────────────────────────────────────

def _extract_txt(data: bytes) -> str:
    return data.decode("utf-8", errors="ignore")


def _extract_pdf(data: bytes) -> str:
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def _extract_docx(data: bytes) -> str:
    from docx import Document as DocxDocument
    doc = DocxDocument(io.BytesIO(data))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


def _extract(filename: str, data: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".txt":   return _extract_txt(data)
    if ext == ".pdf":   return _extract_pdf(data)
    if ext == ".docx":  return _extract_docx(data)
    raise ValueError(f"Unsupported file type: '{ext}'")


# ── Cleaning ──────────────────────────────────────────────────────────────────

def _clean(text: str) -> str:
    text = re.sub(r"(?im)^[\s\-]*page\s*\d+[\s\-]*$", "", text)
    text = re.sub(r"(?im)^\s*\d+\s*$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r" {2,}", " ", text)
    return text.strip()


# ── Internal builder ──────────────────────────────────────────────────────────

def _make_doc(filename: str, data: bytes):
    try:
        cleaned = _clean(_extract(filename, data))
        if not cleaned:
            logger.warning("Skipping '%s': empty after cleaning.", filename)
            return None
        logger.info("  ✓  %s  (%d chars)", filename, len(cleaned))
        return Document(
            page_content=cleaned,
            metadata={
                "source": filename,
                "filename": filename,
                "filetype": Path(filename).suffix.lower().lstrip("."),
            },
        )
    except Exception as exc:
        logger.error("  ✗  %s  →  %s", filename, exc)
        return None


# ── Public API ────────────────────────────────────────────────────────────────

def load_from_uploads(file_list: List[Tuple[str, bytes]]) -> List[Document]:
    """Load documents from (filename, bytes) pairs — used by Streamlit & CLI --files."""
    logger.info("Ingesting %d file(s) …", len(file_list))
    docs = [_make_doc(name, data) for name, data in file_list]
    result = [d for d in docs if d is not None]
    logger.info("Loaded %d / %d document(s).", len(result), len(file_list))
    return result


def load_documents(directory: Path) -> List[Document]:
    """Load all supported documents from a directory — used by CLI default mode."""
    files = [
        f for f in sorted(directory.iterdir())
        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    if not files:
        raise FileNotFoundError(
            f"No .txt / .pdf / .docx files found in '{directory}'."
        )
    logger.info("Found %d file(s) in '%s'", len(files), directory)
    return load_from_uploads([(f.name, f.read_bytes()) for f in files])
