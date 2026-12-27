"""Stage 1c - turn text into vectors.

A small LangChain `Embeddings` adapter around fastembed, which runs embedding models
locally with ONNX Runtime (no PyTorch, no API key, no per-call cost). The default
model, BAAI/bge-small-en-v1.5, produces 384-dimensional normalised vectors and is a
strong small retrieval model.

The same model instance embeds both the documents (at ingest time) and the user's
question (at query time) - vectors from different models are not comparable.
"""

from functools import lru_cache
from pathlib import Path

from langchain_core.embeddings import Embeddings


class FastEmbedEmbeddings(Embeddings):
    def __init__(self, model_name: str, cache_dir: Path | None = None):
        from fastembed import TextEmbedding  # heavy import, done once

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name, cache_dir=str(cache_dir) if cache_dir else None)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self._model.passage_embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        # query_embed applies the model's query-side formatting (bge uses an instruction
        # prefix for queries), which improves question -> passage matching.
        return next(iter(self._model.query_embed(text))).tolist()


@lru_cache(maxsize=2)
def get_embedding_model(model_name: str, cache_dir: Path | None = None) -> Embeddings:
    """Load the model once per process (the first call downloads it, ~70 MB)."""
    return FastEmbedEmbeddings(model_name, cache_dir)
