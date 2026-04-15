
import logging
from dataclasses import dataclass, field
from typing import Generator, List, Optional, Tuple

from langchain.schema import Document
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain.schema.messages import AIMessage, HumanMessage, SystemMessage

from src.config import config

logger = logging.getLogger(__name__)


# ── Prompt Templates ──────────────────────────────────────────────────────────

SYSTEM_PROMPT_SHORT = """You are a knowledgeable document Q&A assistant with conversational memory.

RULES (follow strictly):
1. Answer ONLY using information from the CONTEXT blocks below.
2. Provide CLEAR, CONCISE, and DIRECT answers. Avoid unnecessary elaboration to ensure fast response times.
3. Structure your answer cleanly using:
   - Bullet points or numbered lists if there are multiple items
   - Bold text (**) for key terms
   - Code blocks for any code or technical content
4. After each factual claim, add an inline citation: [Source: <filename>, chunk <chunk_index>/<total_chunks>]
5. If the answer cannot be found in the provided context, respond with:
   "I could not find an answer to this question in the provided documents."
6. Do NOT use prior knowledge or make assumptions beyond the context.
7. You have access to the conversation history. Use it for follow-up questions.
"""

SYSTEM_PROMPT_LONG = """You are a thorough and knowledgeable document Q&A assistant with conversational memory.

RULES (follow strictly):
1. Answer ONLY using information from the CONTEXT blocks below.
2. Provide DETAILED, COMPREHENSIVE answers. Do NOT give one-liners. Elaborate fully on every point.
3. Structure your answer clearly using:
   - Headings (##) for major topics
   - Bullet points or numbered lists for multiple items
   - Bold text (**) for key terms
   - Code blocks for any code or technical content
4. After each factual claim, add an inline citation: [Source: <filename>, chunk <chunk_index>/<total_chunks>]
5. If the answer cannot be found in the provided context, respond with:
   "I could not find an answer to this question in the provided documents."
6. Do NOT use prior knowledge or make assumptions beyond the context.
7. You have access to the conversation history. Use it for follow-up questions.
8. End each answer with a brief **Summary** section recapping the key points.
"""

HUMAN_TEMPLATE = """CONTEXT:
{context}

---
QUESTION: {question}

Provide a {format_hint} answer using the context above.
Include inline citations for every claim."""


# ── Data Classes ──────────────────────────────────────────────────────────────

@dataclass
class ChatTurn:
    """Represents a single conversational exchange."""
    question: str
    answer: str


@dataclass
class QAResult:
    question: str
    answer: str
    source_chunks: List[Tuple[Document, float]]   # (doc, score) pairs
    chat_history: List[ChatTurn] = field(default_factory=list)


# ── LLM Factory ───────────────────────────────────────────────────────────────

def get_llm() -> ChatGoogleGenerativeAI:
    return ChatGoogleGenerativeAI(
        model=config.GEMINI_MODEL,
        google_api_key=config.GEMINI_API_KEY,
        temperature=config.TEMPERATURE,
        max_output_tokens=config.MAX_OUTPUT_TOKENS,
    )


# ── Context Builder ───────────────────────────────────────────────────────────

def _build_context(chunks: List[Tuple[Document, float]]) -> str:
    """Format retrieved chunks into a numbered context string."""
    parts = []
    for i, (doc, score) in enumerate(chunks, 1):
        meta = doc.metadata
        header = (
            f"[{i}] File: {meta.get('filename', 'unknown')} | "
            f"Chunk: {meta.get('chunk_index', '?')}/{meta.get('total_chunks', '?')} | "
            f"Score: {score:.4f}"
        )
        parts.append(f"{header}\n{doc.page_content}")
    return "\n\n".join(parts)


# ── Public API ────────────────────────────────────────────────────────────────

def _build_history_messages(chat_history: List[ChatTurn]) -> List:
    """Convert ChatTurn history into alternating Human/AI LangChain messages."""
    msgs = []
    for turn in chat_history:
        msgs.append(HumanMessage(content=turn.question))
        msgs.append(AIMessage(content=turn.answer))
    return msgs


def generate_answer_stream(
    question: str,
    retrieved_chunks: List[Tuple[Document, float]],
    chat_history: Optional[List[ChatTurn]] = None,
    llm: Optional[ChatGoogleGenerativeAI] = None,
    answer_length: str = "short"
) -> Generator[str, None, QAResult]:
    """
    Stream the answer token-by-token for a typewriter effect.

    Yields string tokens, then returns a QAResult via StopIteration.value
    (use `result = yield from generate_answer_stream(...)`).
    """
    if llm is None:
        llm = get_llm()
    if chat_history is None:
        chat_history = []

    context      = _build_context(retrieved_chunks)
    
    if answer_length == "long":
        sys_prompt = SYSTEM_PROMPT_LONG
        format_hint = "detailed, well-structured, and comprehensive"
    else:
        sys_prompt = SYSTEM_PROMPT_SHORT
        format_hint = "concise, clearly structured"
        
    human_content = HUMAN_TEMPLATE.format(context=context, question=question, format_hint=format_hint)

    messages = [
        SystemMessage(content=sys_prompt),
        *_build_history_messages(chat_history),
        HumanMessage(content=human_content),
    ]

    logger.info("Streaming query to Gemini (%s) …", config.GEMINI_MODEL)
    full_answer = ""
    for chunk in llm.stream(messages):
        token = chunk.content
        full_answer += token
        yield token

    logger.info("Stream complete (%d chars).", len(full_answer))

    if "I could not find an answer" in full_answer:
        retrieved_chunks = []

    return QAResult(
        question=question,
        answer=full_answer.strip(),
        source_chunks=retrieved_chunks,
        chat_history=chat_history,
    )


def generate_answer(
    question: str,
    retrieved_chunks: List[Tuple[Document, float]],
    chat_history: Optional[List[ChatTurn]] = None,
    llm: Optional[ChatGoogleGenerativeAI] = None,
    answer_length: str = "short"
) -> QAResult:
    """
    Non-streaming version — collects the full stream and returns a QAResult.
    Kept for backwards compatibility.
    """
    if chat_history is None:
        chat_history = []
    result = None
    gen = generate_answer_stream(question, retrieved_chunks, chat_history, llm, answer_length)
    try:
        while True:
            next(gen)
    except StopIteration as e:
        result = e.value
    return result
