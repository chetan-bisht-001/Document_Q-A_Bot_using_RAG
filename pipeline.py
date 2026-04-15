"""
pipeline.py - Orchestrate the RAG pipeline.

Usage:
  python pipeline.py --index                         # index documents/ folder
  python pipeline.py --files a.pdf b.docx c.txt      # index specific files
  python pipeline.py --query "..."                   # single query
  python pipeline.py                                 # interactive CLI
"""

import argparse
import logging
import sys
from pathlib import Path
from typing import List

from src.config import config
from src.data_pipeline import ingestion
from src.data_pipeline import chunking
from src.data_pipeline import embeddings as emb_module
from src.data_pipeline import vectorstore as vs_module
from src.qa_pipeline import retrieval as ret_module
from src.qa_pipeline import generation as gen_module

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ── Index Pipelines ───────────────────────────────────────────────────────────

def run_indexing(index_name: str = "default") -> None:
    """Index the default documents/ directory."""
    logger.info("=== INDEXING (directory) ===")
    config.validate_keys()
    docs   = ingestion.load_documents(config.DOCUMENTS_DIR)
    chunks = chunking.split_documents(docs)
    embed  = emb_module.get_embedding_model()
    vs_module.build_and_save_index(chunks, embed, index_name)
    logger.info("=== DONE ===")


def run_indexing_files(file_paths: List[Path], index_name: str = "default") -> None:
    """Index a list of specific files supplied by the user."""
    logger.info("=== INDEXING (%d file(s)) ===", len(file_paths))
    config.validate_keys()
    file_list = []
    for p in file_paths:
        if not p.exists():
            logger.warning("File not found, skipping: %s", p)
            continue
        if p.suffix.lower() not in ingestion.SUPPORTED_EXTENSIONS:
            logger.warning("Unsupported type, skipping: %s", p.name)
            continue
        file_list.append((p.name, p.read_bytes()))

    if not file_list:
        logger.error("No valid files to index.")
        sys.exit(1)

    docs   = ingestion.load_from_uploads(file_list)
    chunks = chunking.split_documents(docs)
    embed  = emb_module.get_embedding_model()
    vs_module.build_and_save_index(chunks, embed, index_name)
    logger.info("=== DONE ===")


# ── Query Pipeline ────────────────────────────────────────────────────────────

def run_query(question: str, top_k: int = config.TOP_K,
              index_name: str = "default") -> gen_module.QAResult:
    config.validate_keys()
    if not vs_module.index_exists(index_name):
        logger.error("No index '%s'. Run indexing first.", index_name)
        sys.exit(1)
    embed  = emb_module.get_embedding_model()
    vs     = vs_module.load_index(embed, index_name)
    chunks = ret_module.retrieve_chunks(question, vs, top_k)
    return gen_module.generate_answer(question, chunks)


# ── CLI ───────────────────────────────────────────────────────────────────────

def _print_result(result: gen_module.QAResult) -> None:
    print("\n" + "=" * 70)
    print(f"QUESTION: {result.question}")
    print("=" * 70)
    print(f"\nANSWER:\n{result.answer}")
    print("\n" + "-" * 70)
    print("SOURCES:")
    for i, (doc, score) in enumerate(result.source_chunks, 1):
        m = doc.metadata
        print(f"  [{i}] {m.get('filename','?')}  chunk {m.get('chunk_index','?')}/{m.get('total_chunks','?')}  score={score:.4f}")
        print(f"      {doc.page_content[:120].replace(chr(10),' ')} …")
    print("=" * 70 + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG Document QA")
    parser.add_argument("--index",  action="store_true", help="Index documents/ directory")
    parser.add_argument("--files",  nargs="+",           help="Index specific files from your machine")
    parser.add_argument("--query",  type=str,            help="Single query then exit")
    parser.add_argument("--top-k",  type=int, default=config.TOP_K)
    parser.add_argument("--index-name", type=str, default="default", help="Named index slot")
    args = parser.parse_args()

    if args.files:
        run_indexing_files([Path(f) for f in args.files], args.index_name)
        return
    if args.index:
        run_indexing(args.index_name)
        return
    if args.query:
        result = run_query(args.query, args.top_k, args.index_name)
        _print_result(result)
        return

    from src.interfaces.cli import interactive_loop
    interactive_loop()


if __name__ == "__main__":
    main()
