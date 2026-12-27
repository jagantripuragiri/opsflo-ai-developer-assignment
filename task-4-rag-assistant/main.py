"""Maintenance RAG Assistant - command-line entry point.

Commands:
    python main.py ingest [--rebuild]          # load -> chunk -> embed -> store in ChromaDB
    python main.py ask "How do I inspect a conveyor belt?"
    python main.py chat                        # interactive Q&A (default when no command)
    python main.py eval [--questions FILE]     # run the test questions, write sample outputs

Every answer is printed together with the retrieved chunks (source file, similarity
score, whether it passed the relevance threshold) and appended to logs/retrieval_logs.jsonl.
"""

import argparse
import json
import logging
import sys
import textwrap
from pathlib import Path

import config
from rag_pipeline import RAGAssistant, RAGResponse, describe_index

DEFAULT_QUESTIONS = config.BASE_DIR / "sample_inputs" / "questions.txt"
DEFAULT_OUTPUT_DIR = config.BASE_DIR / "sample_outputs"
WIDTH = 92


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RAG assistant over maintenance documents.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show debug logs.")
    sub = parser.add_subparsers(dest="command")

    ingest = sub.add_parser("ingest", help="Build / refresh the vector database.")
    ingest.add_argument("--rebuild", action="store_true", help="Force re-embedding all documents.")

    ask = sub.add_parser("ask", help="Ask one question.")
    ask.add_argument("question", help="The question, in quotes.")
    ask.add_argument("--json", action="store_true", help="Print the full JSON response instead.")

    sub.add_parser("chat", help="Interactive question answering.")

    evaluate = sub.add_parser("eval", help="Run every question in a file and save the outputs.")
    evaluate.add_argument("--questions", type=Path, default=DEFAULT_QUESTIONS)
    evaluate.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args(argv)


# ----------------------------------------------------------------------------- display
def render(response: RAGResponse) -> str:
    """Human-readable view: question, retrieved chunks, then the generated answer."""
    lines = ["=" * WIDTH, f"QUESTION: {response.question}", "-" * WIDTH, "RETRIEVED CHUNKS"]
    for chunk in response.retrieved_chunks:
        mark = "USED" if chunk.used_for_answer else f"below threshold {config.MIN_RELEVANCE}"
        lines.append(f"  [{chunk.rank}] {chunk.source}  (chunk {chunk.chunk_id.split('::')[-1]}, "
                     f"score {chunk.score:.3f}, {mark})")
        preview = " ".join(chunk.text.split())
        preview = preview if len(preview) <= 230 else preview[:227] + "..."
        lines.extend(textwrap.wrap(preview, WIDTH - 6, initial_indent="      ", subsequent_indent="      "))
    lines += ["-" * WIDTH, f"ANSWER  [status: {response.status}]"]
    for paragraph in response.answer.splitlines():
        lines.extend(textwrap.wrap(paragraph, WIDTH - 2, initial_indent="  ", subsequent_indent="  ") or [""])
    if response.sources_used:
        lines.append(f"\n  Sources: {', '.join(response.sources_used)}")
    timing = f"retrieval {response.retrieval_ms} ms"
    if response.generation_ms is not None:
        timing += f", generation {response.generation_ms} ms"
    lines += [f"  ({timing})", "=" * WIDTH]
    return "\n".join(lines)


# ----------------------------------------------------------------------------- commands
def run_chat(assistant: RAGAssistant) -> None:
    print("Maintenance RAG Assistant - ask a question ('exit' to quit).")
    while True:
        try:
            question = input("\nQuestion: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if question.lower() in {"exit", "quit", "q"}:
            return
        if question:
            print(render(assistant.ask(question)))


def run_eval(assistant: RAGAssistant, questions_file: Path, output_dir: Path) -> int:
    if not questions_file.exists():
        print(f"Questions file not found: {questions_file}", file=sys.stderr)
        return 1
    questions = [
        line.strip() for line in questions_file.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    output_dir.mkdir(parents=True, exist_ok=True)

    responses = []
    for number, question in enumerate(questions, start=1):
        print(f"[{number}/{len(questions)}] {question}", file=sys.stderr)
        responses.append(assistant.ask(question))

    (output_dir / "rag_results.json").write_text(
        json.dumps([r.model_dump() for r in responses], indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (output_dir / "rag_results_readable.txt").write_text(
        "\n\n".join(render(r) for r in responses) + "\n", encoding="utf-8"
    )
    summary = {}
    for r in responses:
        summary[r.status] = summary.get(r.status, 0) + 1
    print(f"\nSaved {len(responses)} results to {output_dir}. Status counts: {summary}", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.WARNING,
                        format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "httpcore", "google_genai", "urllib3", "chromadb"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    try:
        assistant = RAGAssistant(rebuild_index=getattr(args, "rebuild", False))
    except (FileNotFoundError, ValueError) as exc:
        print(f"Setup error: {exc}", file=sys.stderr)
        return 1
    print(describe_index(assistant.index_stats), file=sys.stderr)

    if args.command == "ingest":
        return 0
    if args.command == "ask":
        response = assistant.ask(args.question)
        print(response.model_dump_json(indent=2) if args.json else render(response))
        return 0
    if args.command == "eval":
        return run_eval(assistant, args.questions, args.output_dir)
    run_chat(assistant)
    return 0


if __name__ == "__main__":
    sys.exit(main())
