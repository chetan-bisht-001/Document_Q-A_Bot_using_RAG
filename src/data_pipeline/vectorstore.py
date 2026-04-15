"""
vectorstore.py - Build and load a FAISS vector index.

Supports named indexes so different document sets don't collide.
"""

import logging
import time
from pathlib import Path
from typing import List

from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.config import config

logger = logging.getLogger(__name__)


def _index_path(name: str = "default") -> Path:
    return config.VECTORSTORE_DIR / name


def build_and_save_index(
    chunks: List[Document],
    embedding_model: GoogleGenerativeAIEmbeddings,
    index_name: str = "default",
) -> FAISS:
    """Embed chunks in batches with automatic retries for rate limits."""
    logger.info("Building FAISS index (%d chunks) …", len(chunks))
    
    batch_size = 80  # Keeps us under the 100 requests/minute limitation
    vectorstore = None
    
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i:i + batch_size]
        logger.info("Processing chunk batch %d to %d...", i + 1, min(i + batch_size, len(chunks)))
        
        success = False
        attempts = 0
        while not success and attempts < 3:
            try:
                if vectorstore is None:
                    vectorstore = FAISS.from_documents(batch, embedding_model)
                else:
                    vectorstore.add_documents(batch)
                success = True
            except Exception as e:
                error_msg = str(e).lower()
                if "429" in error_msg or "quota" in error_msg:
                    attempts += 1
                    logger.warning(
                        "Hit Gemini rate limit (429)! Sleeping 60s before retry %d/3...", attempts
                    )
                    time.sleep(60)
                else:
                    raise e
                    
        if not success:
            raise RuntimeError(f"Failed to embed batch {i}-{i+batch_size} after 3 rate limit retries.")
            
    path = _index_path(index_name)
    path.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(path))
    logger.info("✓ Index saved → '%s'", path)
    return vectorstore


def load_index(
    embedding_model: GoogleGenerativeAIEmbeddings,
    index_name: str = "default",
) -> FAISS:
    """Load a previously saved FAISS index by name."""
    path = _index_path(index_name)
    if not (path / "index.faiss").exists():
        raise FileNotFoundError(
            f"No index '{index_name}' found at '{path}'. "
            "Upload documents and build the index first."
        )
    logger.info("Loading FAISS index '%s' …", index_name)
    vs = FAISS.load_local(
        str(path),
        embeddings=embedding_model,
        allow_dangerous_deserialization=True,
    )
    logger.info("✓ Index loaded.")
    return vs


def index_exists(index_name: str = "default") -> bool:
    return (_index_path(index_name) / "index.faiss").exists()


def list_indexes() -> List[str]:
    """Return names of all saved indexes."""
    base = config.VECTORSTORE_DIR
    if not base.exists():
        return []
    return [p.name for p in base.iterdir() if p.is_dir() and (p / "index.faiss").exists()]
