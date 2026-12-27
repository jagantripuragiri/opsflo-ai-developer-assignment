"""Stage 1d - persist chunk embeddings in ChromaDB.

Indexing is incremental-aware: a fingerprint of (document contents + chunk settings +
embedding model) is saved next to the database. If nothing changed, `build_index`
reuses the existing collection instead of re-embedding every document on each run.
"""

import hashlib
import json
import logging
from dataclasses import dataclass
from pathlib import Path

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

logger = logging.getLogger(__name__)

MANIFEST_NAME = "index_manifest.json"


@dataclass
class IndexStats:
    documents: int
    chunks: int
    rebuilt: bool
    fingerprint: str


def open_vector_store(embedding: Embeddings, persist_dir: Path, collection_name: str) -> Chroma:
    """Open (or create) the persistent collection using cosine distance.

    With cosine space, LangChain converts distance to a relevance score as
    `1 - distance`, i.e. the cosine similarity (1.0 = identical meaning).
    """
    persist_dir.mkdir(parents=True, exist_ok=True)
    return Chroma(
        collection_name=collection_name,
        embedding_function=embedding,
        persist_directory=str(persist_dir),
        collection_configuration={"hnsw": {"space": "cosine"}},
    )


def compute_fingerprint(chunks: list[Document], settings: dict) -> str:
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True).encode())
    for chunk in chunks:
        digest.update(chunk.metadata["chunk_id"].encode())
        digest.update(chunk.page_content.encode())
    return digest.hexdigest()[:16]


def build_index(
    chunks: list[Document],
    embedding: Embeddings,
    persist_dir: Path,
    collection_name: str,
    settings: dict,
    force: bool = False,
) -> tuple[Chroma, IndexStats]:
    """Make sure the collection contains exactly `chunks`; rebuild only when needed."""
    fingerprint = compute_fingerprint(chunks, settings)
    manifest_path = persist_dir / MANIFEST_NAME
    store = open_vector_store(embedding, persist_dir, collection_name)
    document_count = len({c.metadata["source"] for c in chunks})

    previous = _read_manifest(manifest_path)
    up_to_date = (
        not force
        and previous.get("fingerprint") == fingerprint
        and store._collection.count() == len(chunks)
    )
    if up_to_date:
        logger.info("Vector index is up to date (%s chunks) - skipping re-embedding.", len(chunks))
        return store, IndexStats(document_count, len(chunks), rebuilt=False, fingerprint=fingerprint)

    # Drop the old collection so deleted / edited chunks do not linger.
    store.delete_collection()
    store = open_vector_store(embedding, persist_dir, collection_name)
    store.add_documents(chunks, ids=[c.metadata["chunk_id"] for c in chunks])

    manifest_path.write_text(
        json.dumps({"fingerprint": fingerprint, "chunks": len(chunks), "settings": settings}, indent=2),
        encoding="utf-8",
    )
    logger.info("Indexed %s chunks from %s documents.", len(chunks), document_count)
    return store, IndexStats(document_count, len(chunks), rebuilt=True, fingerprint=fingerprint)


def _read_manifest(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
