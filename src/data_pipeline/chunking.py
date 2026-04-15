"""
chunking.py - Split documents into overlapping chunks with metadata.

Strategy: RecursiveCharacterTextSplitter (paragraph → sentence → word).
This preserves semantic boundaries better than naive fixed-size splitting.
"""

import logging
from typing import List

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter

from src.config import config

logger = logging.getLogger(__name__)


def split_documents(documents: List[Document]) -> List[Document]:
    """
    Split a list of Documents into smaller overlapping chunks.

    Each chunk inherits the parent's metadata and gains two extra fields:
        - chunk_index : position of this chunk within its source document
        - total_chunks: total number of chunks from that document
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    all_chunks: List[Document] = []

    for doc in documents:
        raw_chunks = splitter.split_documents([doc])

        # Attach positional metadata
        for idx, chunk in enumerate(raw_chunks):
            chunk.metadata["chunk_index"] = idx + 1
            chunk.metadata["total_chunks"] = len(raw_chunks)

        logger.info(
            "  '%s' → %d chunks", doc.metadata.get("filename", "?"), len(raw_chunks)
        )
        all_chunks.extend(raw_chunks)

    logger.info("Total chunks created: %d", len(all_chunks))
    return all_chunks
