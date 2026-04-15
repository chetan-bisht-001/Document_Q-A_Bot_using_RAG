"""
retrieval.py - Hybrid search: semantic (FAISS) + keyword (BM25), fused via RRF.

How it works:
  1. Semantic Search  — embed the query and find the top candidates via cosine
                        similarity in the FAISS vector index.
  2. Keyword Search   — tokenise the query and all chunks then score with BM25
                        (Best-Match 25), a proven TF-IDF variant that excels at
                        exact-term and rare-word matches.
  3. Reciprocal Rank Fusion (RRF) — merges both ranked lists into one without
                        needing to normalise incompatible score scales.
                        RRF score = Σ 1/(k + rank_i)  where k=60 (standard).
"""

import logging
from typing import Dict, List, Optional, Tuple

from langchain.schema import Document
from langchain_community.vectorstores import FAISS
from rank_bm25 import BM25Okapi
from src.config import config

logger = logging.getLogger(__name__)

# ── Reciprocal Rank Fusion ─────────────────────────────────────────────────────

_RRF_K = 60  # Standard constant; higher = smoother blend, lower = winner-takes-all


def _rrf_score(rank: int, k: int = _RRF_K) -> float:
    return 1.0 / (k + rank)


def _reciprocal_rank_fusion(
    *ranked_lists: List[Document],
) -> List[Tuple[Document, float]]:
    """
    Merge multiple ranked doc lists with RRF.
    Returns (Document, rrf_score) pairs sorted by descending score.
    """
    scores: Dict[str, float] = {}
    docs_by_id: Dict[str, Document] = {}

    for ranked in ranked_lists:
        for rank, doc in enumerate(ranked, start=1):
            # Use page_content as a stable identity key
            doc_id = hash(doc.page_content)
            doc_id_str = str(doc_id)
            docs_by_id[doc_id_str] = doc
            scores[doc_id_str] = scores.get(doc_id_str, 0.0) + _rrf_score(rank)

    fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [(docs_by_id[did], score) for did, score in fused]


# ── BM25 Index Builder ─────────────────────────────────────────────────────────

def _build_bm25(docs: List[Document]) -> BM25Okapi:
    """Build a BM25 index from a list of Documents."""
    tokenised = [doc.page_content.lower().split() for doc in docs]
    return BM25Okapi(tokenised)


def _bm25_search(
    query: str,
    docs: List[Document],
    bm25: BM25Okapi,
    top_k: int,
) -> List[Document]:
    """Return the top-k documents ranked by BM25 score."""
    scores = bm25.get_scores(query.lower().split())
    ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    return [docs[i] for i in ranked_indices[:top_k]]


# ── Public API ─────────────────────────────────────────────────────────────────

def retrieve_chunks(
    query: str,
    vectorstore: FAISS,
    top_k: int = config.TOP_K,
    bm25_index: Optional[BM25Okapi] = None,
    all_docs: Optional[List[Document]] = None,
) -> List[Tuple[Document, float]]:
    """
    Hybrid retrieval: semantic (FAISS) + keyword (BM25) fused with RRF.

    Args:
        query       : Natural language question.
        vectorstore : Loaded FAISS index.
        top_k       : Number of chunks to return.
        bm25_index  : Pre-built BM25Okapi index (optional).
                      If None, falls back to pure semantic search.
        all_docs    : All Document chunks used to build the BM25 index.

    Returns:
        List of (Document, rrf_score) tuples, best first.
    """
    fetch_k = top_k * 3  # Over-fetch so RRF has more candidates to rerank

    # ── 1. Semantic search ──────────────────────────────────────────────────────
    semantic_results: List[Tuple[Document, float]] = (
        vectorstore.similarity_search_with_score(query, k=fetch_k)
    )
    semantic_docs = [doc for doc, _ in semantic_results]
    logger.info("Semantic search returned %d candidates.", len(semantic_docs))

    # ── 2. BM25 keyword search ──────────────────────────────────────────────────
    if bm25_index is not None and all_docs is not None:
        keyword_docs = _bm25_search(query, all_docs, bm25_index, top_k=fetch_k)
        logger.info("BM25 keyword search returned %d candidates.", len(keyword_docs))
    else:
        keyword_docs = semantic_docs  # graceful fallback to semantic only
        logger.info("BM25 index not available — using pure semantic search.")

    # ── 3. Fuse with Reciprocal Rank Fusion ────────────────────────────────────
    fused = _reciprocal_rank_fusion(semantic_docs, keyword_docs)
    results = fused[:top_k]

    for i, (doc, score) in enumerate(results, 1):
        logger.debug(
            "  [%d] rrf_score=%.4f  file='%s'  chunk=%s/%s",
            i,
            score,
            doc.metadata.get("filename", "?"),
            doc.metadata.get("chunk_index", "?"),
            doc.metadata.get("total_chunks", "?"),
        )

    return results
