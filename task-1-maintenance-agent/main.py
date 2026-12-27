"""Intelligent Maintenance Agent - command-line entry point.

Workflow for every complaint:
    accept text -> classify (category + priority) -> validate -> JSON -> store in SQLite -> confirm

Usage examples:
    python main.py                                   # interactive mode
    python main.py -c "Motor wiring is damaged"      # single complaint
    python main.py --file sample_inputs/complaints.txt --output sample_outputs/results.json
    python main.py --list --priority High            # read back stored records
    python main.py --rules-only -c "Belt is noisy"   # offline keyword baseline
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import config
from classifier import MaintenanceClassifier
from database import ComplaintRepository
from models import Category, ComplaintRecord, Priority


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Classify and store maintenance complaints.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("-c", "--complaint", help="A single complaint to process.")
    source.add_argument("-f", "--file", type=Path, help="Text file with one complaint per line.")
    source.add_argument("--list", action="store_true", help="List stored complaints and exit.")

    parser.add_argument("-o", "--output", type=Path, help="Also write the JSON results to this file.")
    parser.add_argument("--rules-only", action="store_true", help="Skip the LLM; use keyword rules.")
    parser.add_argument("--no-store", action="store_true", help="Classify without saving to the DB.")
    parser.add_argument("--db", type=Path, default=config.DB_PATH, help="SQLite database path.")
    parser.add_argument("--priority", choices=[p.value for p in Priority], help="Filter for --list.")
    parser.add_argument("--category", choices=[c.value for c in Category], help="Filter for --list.")
    parser.add_argument("--limit", type=int, default=20, help="Max rows for --list.")
    parser.add_argument("-v", "--verbose", action="store_true", help="Show debug logs.")
    return parser.parse_args(argv)


def process_complaint(
    text: str,
    classifier: MaintenanceClassifier,
    repository: ComplaintRepository | None,
) -> ComplaintRecord | None:
    """Run the full pipeline for one complaint. Returns None if the input is invalid."""
    try:
        record = classifier.classify(text)
    except ValueError as exc:  # input validation (empty / too long)
        print(f"Skipped invalid complaint: {exc}", file=sys.stderr)
        return None

    if repository is not None:
        try:
            record = repository.insert(record)
        except Exception as exc:  # the result is still printed even if storage fails
            print(f"Warning: could not store record in the database ({exc})", file=sys.stderr)

    print(json.dumps(record.to_output_dict(), indent=4, ensure_ascii=False))
    if record.id is not None:
        print(f"Stored as record #{record.id} in {repository.db_path.name}\n")
    return record


def read_complaints_file(path: Path) -> list[str]:
    """One complaint per line; blank lines and lines starting with # are ignored."""
    lines = path.read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.lstrip().startswith("#")]


def interactive_loop(classifier: MaintenanceClassifier, repository: ComplaintRepository | None):
    print("Intelligent Maintenance Agent - type a complaint and press Enter ('exit' to quit).")
    while True:
        try:
            text = input("\nEnter maintenance complaint: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text.lower() in {"exit", "quit", "q"}:
            break
        if text:
            process_complaint(text, classifier, repository)


def list_records(repository: ComplaintRepository, args: argparse.Namespace) -> None:
    records = repository.fetch(
        limit=args.limit,
        priority=Priority(args.priority) if args.priority else None,
        category=Category(args.category) if args.category else None,
    )
    print(json.dumps([r.to_output_dict() for r in records], indent=4, ensure_ascii=False))
    print(f"\n{len(records)} record(s). Totals by priority: {repository.count_by('priority')}")


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )
    # Third-party HTTP clients are very chatty at DEBUG level.
    for noisy in ("httpx", "httpcore", "google_genai", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    repository = None if args.no_store and not args.list else ComplaintRepository(args.db)

    if args.list:
        list_records(repository, args)
        return 0

    classifier = MaintenanceClassifier(use_llm=not args.rules_only)
    print(f"[classification method: {classifier.active_method.value}]\n", file=sys.stderr)

    if args.complaint:
        records = [process_complaint(args.complaint, classifier, repository)]
    elif args.file:
        if not args.file.exists():
            print(f"File not found: {args.file}", file=sys.stderr)
            return 1
        records = [process_complaint(t, classifier, repository) for t in read_complaints_file(args.file)]
    else:
        interactive_loop(classifier, repository)
        return 0

    records = [r for r in records if r is not None]
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps([r.to_output_dict() for r in records], indent=4, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Wrote {len(records)} result(s) to {args.output}", file=sys.stderr)
    return 0 if records else 1


if __name__ == "__main__":
    sys.exit(main())
