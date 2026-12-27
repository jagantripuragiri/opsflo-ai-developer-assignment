"""Loading, chunking and indexing - offline (fake embeddings, temp directories)."""

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

import config
from chunking import split_documents
from document_loader import load_documents
from vector_store import build_index


def test_loads_all_knowledge_base_documents_with_metadata():
    docs = load_documents(config.DOCUMENTS_DIR)
    assert len(docs) >= 5
    for doc in docs:
        assert doc.metadata["source"].endswith(".txt")
        assert doc.metadata["title"]
        assert doc.metadata["doc_type"] != "unknown"


def test_loader_skips_empty_and_unsupported_files(tmp_path):
    (tmp_path / "manual.txt").write_text("Pump Manual\nDocument type: Manual\nCheck oil.", encoding="utf-8")
    (tmp_path / "empty.txt").write_text("   ", encoding="utf-8")
    (tmp_path / "image.png").write_bytes(b"\x89PNG")
    docs = load_documents(tmp_path)
    assert [d.metadata["source"] for d in docs] == ["manual.txt"]
    assert docs[0].metadata["doc_type"] == "Manual"


def test_loader_errors_on_missing_or_empty_folder(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_documents(tmp_path / "missing")
    with pytest.raises(ValueError):
        load_documents(tmp_path)


def test_chunks_respect_size_and_carry_metadata():
    docs = load_documents(config.DOCUMENTS_DIR)
    chunks = split_documents(docs, chunk_size=600, chunk_overlap=100)
    assert len(chunks) > len(docs)
    assert all(len(c.page_content) <= 600 for c in chunks)
    ids = [c.metadata["chunk_id"] for c in chunks]
    assert len(ids) == len(set(ids))  # unique, stable ids
    assert all("source" in c.metadata and "chunk_index" in c.metadata for c in chunks)


def test_overlap_must_be_smaller_than_chunk_size():
    with pytest.raises(ValueError):
        split_documents([], chunk_size=100, chunk_overlap=100)


def test_index_is_reused_when_unchanged_and_rebuilt_when_changed(tmp_path):
    embedding = DeterministicFakeEmbedding(size=32)
    docs = load_documents(config.DOCUMENTS_DIR)
    chunks = split_documents(docs, 600, 100)
    settings = {"embedding_model": "fake", "chunk_size": 600, "chunk_overlap": 100}

    store, first = build_index(chunks, embedding, tmp_path, "test", settings)
    assert first.rebuilt and store._collection.count() == len(chunks)

    _, second = build_index(chunks, embedding, tmp_path, "test", settings)
    assert not second.rebuilt

    store, third = build_index(chunks[:-3], embedding, tmp_path, "test", settings)
    assert third.rebuilt and store._collection.count() == len(chunks) - 3
