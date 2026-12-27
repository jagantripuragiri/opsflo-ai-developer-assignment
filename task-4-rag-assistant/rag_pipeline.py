"""Wires the RAG stages together and logs every query.

    question -> embed -> similarity search (top-k) -> relevance gate -> LLM -> answer
                                                         |
                                        no chunk above threshold -> refuse, no LLM call

Response statuses:
    answered          - LLM answered from the retrieved context
    not_in_context    - chunks were relevant enough to try, but the LLM found no answer in them
    out_of_scope      - no chunk passed the relevance threshold; refused without calling the LLM
    llm_error         - retrieval worked but the LLM call failed (chunks are still shown/logged)
"""

import json
import logging
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

import config
from chunking import split_documents
from document_loader import load_documents
from embeddings import get_embedding_model
from llm_handler import INSUFFICIENT_INFO_MESSAGE, AnswerGenerator
from retriever import RetrievedChunk, retrieve
from vector_store import IndexStats, build_index

logger = logging.getLogger(__name__)

Status = Literal["answered", "not_in_context", "out_of_scope", "llm_error"]


class RAGResponse(BaseModel):
    timestamp: str = Field(default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds"))
    question: str
    answer: str
    status: Status
    retrieved_chunks: list[RetrievedChunk]
    sources_used: list[str]
    retrieval_ms: int
    generation_ms: int | None = None
    settings: dict


class RAGAssistant:
    def __init__(self, rebuild_index: bool = False, log_file: Path | None = config.LOG_FILE):
        self.settings = {
            "embedding_model": config.EMBEDDING_MODEL,
            "chunk_size": config.CHUNK_SIZE,
            "chunk_overlap": config.CHUNK_OVERLAP,
            "top_k": config.TOP_K,
            "min_relevance": config.MIN_RELEVANCE,
            "llm_model": config.GEMINI_MODEL,
        }
        self.log_file = log_file

        embedding = get_embedding_model(config.EMBEDDING_MODEL, config.EMBEDDING_CACHE_DIR)
        documents = load_documents(config.DOCUMENTS_DIR)
        chunks = split_documents(documents, config.CHUNK_SIZE, config.CHUNK_OVERLAP)
        index_settings = {k: self.settings[k] for k in ("embedding_model", "chunk_size", "chunk_overlap")}
        self.store, self.index_stats = build_index(
            chunks, embedding, config.VECTOR_DB_DIR, config.COLLECTION_NAME, index_settings, force=rebuild_index
        )
        self._generator: AnswerGenerator | None = None  # created on first question

    @property
    def generator(self) -> AnswerGenerator:
        if self._generator is None:
            self._generator = AnswerGenerator(
                config.GEMINI_API_KEY, config.GEMINI_MODEL, config.LLM_TIMEOUT_SECONDS, config.LLM_MAX_RETRIES
            )
        return self._generator

    def ask(self, question: str) -> RAGResponse:
        question = " ".join(question.split())
        if not question:
            raise ValueError("question is empty")

        start = time.perf_counter()
        candidates = retrieve(self.store, question, config.TOP_K, config.MIN_RELEVANCE)
        retrieval_ms = int((time.perf_counter() - start) * 1000)
        context_chunks = [c for c in candidates if c.used_for_answer]

        generation_ms = None
        if not context_chunks:
            # Retrieval gate: nothing in the knowledge base is about this question.
            answer, status = INSUFFICIENT_INFO_MESSAGE, "out_of_scope"
        else:
            start = time.perf_counter()
            try:
                answer = self.generator.generate(question, context_chunks)
                status = "not_in_context" if INSUFFICIENT_INFO_MESSAGE.lower() in answer.lower() else "answered"
            except Exception as exc:  # network / quota / auth / missing key
                logger.error("LLM call failed: %s: %s", type(exc).__name__, exc)
                answer = f"Could not generate an answer (LLM error: {type(exc).__name__}). Retrieved chunks are shown below."
                status = "llm_error"
            generation_ms = int((time.perf_counter() - start) * 1000)

        response = RAGResponse(
            question=question,
            answer=answer,
            status=status,
            retrieved_chunks=candidates,
            sources_used=cited_sources(answer, context_chunks) if status == "answered" else [],
            retrieval_ms=retrieval_ms,
            generation_ms=generation_ms,
            settings=self.settings,
        )
        self._log(response)
        return response

    def _log(self, response: RAGResponse) -> None:
        """Append one JSON object per line (JSONL): query, chunks, scores, sources, answer."""
        if self.log_file is None:
            return
        try:
            self.log_file.parent.mkdir(parents=True, exist_ok=True)
            with self.log_file.open("a", encoding="utf-8") as handle:
                handle.write(response.model_dump_json() + "\n")
        except OSError as exc:
            logger.warning("Could not write retrieval log: %s", exc)


def cited_sources(answer: str, context_chunks: list[RetrievedChunk]) -> list[str]:
    """Source files of the passages the answer actually cites ([1], [2][3], ...).

    Falls back to every context passage if the model forgot to cite anything.
    """
    numbers = {int(n) for n in re.findall(r"\[(\d+)\]", answer)}
    cited = [context_chunks[n - 1] for n in sorted(numbers) if 1 <= n <= len(context_chunks)]
    return sorted({c.source for c in (cited or context_chunks)})


def describe_index(stats: IndexStats) -> str:
    action = "built" if stats.rebuilt else "loaded (unchanged)"
    return f"Vector index {action}: {stats.chunks} chunks from {stats.documents} documents."
