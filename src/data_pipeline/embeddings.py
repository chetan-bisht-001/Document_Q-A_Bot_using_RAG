"""
embeddings.py - Create a Google Generative AI embedding model instance.

Uses Google's Gemini embeddings (models/gemini-embedding-001).
"""

import logging

from langchain_google_genai import GoogleGenerativeAIEmbeddings

from src.config import config

logger = logging.getLogger(__name__)


def get_embedding_model() -> GoogleGenerativeAIEmbeddings:
    """
    Return a configured GoogleGenerativeAIEmbeddings instance.
    """
    logger.info(
        "Initialising embedding model: %s",
        config.EMBEDDING_MODEL,
    )
    return GoogleGenerativeAIEmbeddings(
        model=config.EMBEDDING_MODEL,
        google_api_key=config.GEMINI_API_KEY,
    )
