"""Question-answering flow with a fake vector store and fake LLM (no network)."""

import json

import pytest
from langchain_core.documents import Document

from llm_handler import INSUFFICIENT_INFO_MESSAGE, format_context
from rag_pipeline import RAGAssistant, cited_sources
from retriever import RetrievedChunk, retrieve


class FakeStore:
    def __init__(self, scored):
        self.scored = scored

    def similarity_search_with_relevance_scores(self, query, k):
        return self.scored[:k]


class FakeGenerator:
    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.calls = reply, error, 0

    def generate(self, question, chunks):
        self.calls += 1
        if self.error:
            raise self.error
        return self.reply


def doc(source, index, text="Check belt tension."):
    return Document(page_content=text, metadata={"source": source, "chunk_id": f"{source}::{index}", "title": "T"})


def make_assistant(tmp_path, scored, generator):
    assistant = RAGAssistant.__new__(RAGAssistant)  # skip real model/index loading
    assistant.store = FakeStore(scored)
    assistant.settings = {"test": True}
    assistant.log_file = tmp_path / "log.jsonl"
    assistant._generator = generator
    return assistant


def test_retrieve_flags_chunks_below_threshold():
    store = FakeStore([(doc("a.txt", 0), 0.82), (doc("b.txt", 1), 0.41)])
    chunks = retrieve(store, "q", k=4, min_relevance=0.6)
    assert [c.used_for_answer for c in chunks] == [True, False]
    assert chunks[0].rank == 1 and chunks[0].source == "a.txt"


def test_answer_uses_only_relevant_chunks_and_is_logged(tmp_path):
    generator = FakeGenerator(reply="Adjust the tension [1].")
    assistant = make_assistant(tmp_path, [(doc("a.txt", 0), 0.8), (doc("b.txt", 0), 0.3)], generator)

    response = assistant.ask("  Why is the belt   vibrating? ")
    assert response.status == "answered"
    assert response.question == "Why is the belt vibrating?"
    assert response.sources_used == ["a.txt"]
    assert len(response.retrieved_chunks) == 2  # rejected candidate still visible in output

    logged = json.loads((tmp_path / "log.jsonl").read_text().splitlines()[0])
    assert logged["question"] == response.question
    assert logged["retrieved_chunks"][0]["score"] == 0.8
    assert logged["answer"] == "Adjust the tension [1]."


def test_out_of_scope_question_is_refused_without_calling_llm(tmp_path):
    generator = FakeGenerator(reply="should not be used")
    assistant = make_assistant(tmp_path, [(doc("a.txt", 0), 0.42)], generator)
    response = assistant.ask("Who invented the telephone?")
    assert response.status == "out_of_scope"
    assert response.answer == INSUFFICIENT_INFO_MESSAGE
    assert generator.calls == 0


def test_llm_saying_not_found_is_labelled_not_in_context(tmp_path):
    generator = FakeGenerator(reply=INSUFFICIENT_INFO_MESSAGE)
    assistant = make_assistant(tmp_path, [(doc("a.txt", 0), 0.7)], generator)
    response = assistant.ask("Gearbox bolt torque?")
    assert response.status == "not_in_context"
    assert response.sources_used == []


def test_llm_failure_still_returns_chunks(tmp_path):
    assistant = make_assistant(tmp_path, [(doc("a.txt", 0), 0.9)], FakeGenerator(error=TimeoutError()))
    response = assistant.ask("How do I inspect a belt?")
    assert response.status == "llm_error"
    assert response.retrieved_chunks[0].source == "a.txt"


def test_empty_question_is_rejected(tmp_path):
    with pytest.raises(ValueError):
        make_assistant(tmp_path, [], FakeGenerator()).ask("   ")


def chunk(source, rank=1):
    return RetrievedChunk(rank=rank, chunk_id=f"{source}::0", source=source, title="", score=0.9,
                          text=f"text of {source}", used_for_answer=True)


def test_context_is_numbered_with_sources():
    context = format_context([chunk("a.txt"), chunk("b.txt", 2)])
    assert context.startswith("[1] (source: a.txt)\ntext of a.txt")
    assert "[2] (source: b.txt)" in context


def test_cited_sources_parses_citations_and_falls_back():
    chunks = [chunk("a.txt"), chunk("b.txt", 2), chunk("c.txt", 3)]
    assert cited_sources("Do X [3] then Y [1][3].", chunks) == ["a.txt", "c.txt"]
    assert cited_sources("No citations here, or [9].", chunks) == ["a.txt", "b.txt", "c.txt"]
