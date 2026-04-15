"""config.py — Centralised settings loaded from environment variables."""

import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────────────
GEMINI_API_KEY: str  = os.getenv("GEMINI_API_KEY", "")

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE_DIR        = Path(__file__).resolve().parent.parent.parent
DOCUMENTS_DIR   = BASE_DIR / "documents"        # default CLI document folder
VECTORSTORE_DIR = BASE_DIR / "vectorstore_index"
UPLOADS_DIR     = BASE_DIR / "uploaded_docs"    # where Streamlit saves uploads

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE    = 800
CHUNK_OVERLAP = 100

# ── Embedding ─────────────────────────────────────────────────────────────────
EMBEDDING_MODEL      = "models/gemini-embedding-001"
EMBEDDING_BATCH_SIZE = 100

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K          = 4
HYBRID_SEARCH  = True  # Set False to revert to pure semantic search (FAISS only)

# ── Generation ────────────────────────────────────────────────────────────────
GEMINI_MODEL      = "gemini-flash-latest"
TEMPERATURE       = 0.3
MAX_OUTPUT_TOKENS = 1024


def validate_keys() -> None:
    missing = [k for k, v in [("GEMINI_API_KEY",  GEMINI_API_KEY)] if not v]
    if missing:
        raise EnvironmentError(
            f"Missing environment variables: {', '.join(missing)}\n"
            "Copy .env.example → .env and fill in your keys."
        )
