"""Stage 2a - similarity search: question -> most relevant chunks."""

from pydantic import BaseModel
from langchain_core.vectorstores import VectorStore


class RetrievedChunk(BaseModel):
    rank: int
    chunk_id: str
    source: str
    title: str
    score: float          # cosine similarity, higher = more relevant
    text: str
    used_for_answer: bool  # False when the score is below the relevance threshold


def retrieve(store: VectorStore, query: str, k: int, min_relevance: float) -> list[RetrievedChunk]:
    """Top-k search returning every candidate, flagged by whether it passes the threshold.

    Returning the rejected candidates too (instead of silently dropping them) makes the
    logs useful for tuning MIN_RELEVANCE and for explaining refusals.
    """
    results = store.similarity_search_with_relevance_scores(query, k=k)
    return [
        RetrievedChunk(
            rank=rank,
            chunk_id=doc.metadata.get("chunk_id", "?"),
            source=doc.metadata.get("source", "?"),
            title=doc.metadata.get("title", ""),
            score=round(float(score), 4),
            text=doc.page_content,
            used_for_answer=score >= min_relevance,
        )
        for rank, (doc, score) in enumerate(results, start=1)
    ]
