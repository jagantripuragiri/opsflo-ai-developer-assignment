# OpsFlo AI Developer Intern – Technical Assessment

My implementation of the OpsFlo AI Developer technical assessment. The brief asks for one task
from each group:

| Group | Selected task | Folder |
|---|---|---|
| 1 | **Task 1 – Intelligent Maintenance Agent** (Agentic AI + SQL) | [`task-1-maintenance-agent/`](task-1-maintenance-agent/) |
| 2 | **Task 4 – Retrieval-Based AI Assistant** (RAG) | [`task-4-rag-assistant/`](task-4-rag-assistant/) |

- **Task 1** turns a free-text maintenance complaint into validated JSON with a category
  (Electrical / Mechanical / Sensor / Unknown) and a priority (Low / Medium / High), then stores
  it in SQLite. The LLM's output is schema-constrained, and a rule-based classifier takes over if
  the LLM is unavailable.
- **Task 4** answers maintenance questions strictly from a knowledge base of maintenance documents:
  - chunking, then local embeddings, then ChromaDB, then top-k retrieval, then a grounded Gemini answer with citations;
  - the retrieved chunks and their similarity scores are displayed and logged;
  - out-of-scope questions are refused.

## Technologies

| Area | Used |
|---|---|
| Language | Python 3.10+ (developed on 3.13) |
| LLM | Google Gemini (`gemini-3.5-flash-lite`) via `langchain-google-genai` |
| Framework | LangChain (`langchain-core`, `langchain-text-splitters`, `langchain-chroma`) |
| Validation | Pydantic v2 (structured LLM output, records, responses) |
| SQL database | SQLite (Python's built-in `sqlite3`) |
| Embeddings | `BAAI/bge-small-en-v1.5`, run locally with fastembed (ONNX Runtime) |
| Vector database | ChromaDB (persistent, cosine similarity) |
| Testing | pytest: 35 offline tests (LLM and embeddings faked; no key needed) |

## Repository structure

```
opsflo-ai-developer-assignment/
├── README.md                     ← you are here
├── requirements.txt              ← installs both tasks
├── .gitignore
├── task-1-maintenance-agent/
│   ├── main.py  classifier.py  prompt.py  models.py  database.py  config.py
│   ├── requirements.txt  .env.example  README.md
│   ├── sample_inputs/complaints.txt
│   ├── sample_outputs/           llm_results.json, rule_based_results.json, console_output.txt, db_query_high_priority.txt
│   ├── tests/
│   └── database/                 maintenance.db (created at runtime)
├── task-4-rag-assistant/
│   ├── main.py  rag_pipeline.py  document_loader.py  chunking.py  embeddings.py
│   ├── vector_store.py  retriever.py  llm_handler.py  config.py
│   ├── requirements.txt  .env.example  README.md
│   ├── documents/                6 maintenance documents (knowledge base)
│   ├── sample_inputs/questions.txt
│   ├── sample_outputs/           rag_results.json, rag_results_readable.txt, retrieval_logs_sample.jsonl
│   ├── tests/
│   ├── vector_db/                ChromaDB files (created at runtime)
│   └── logs/                     retrieval_logs.jsonl (created at runtime)
└── documentation/
    ├── architecture.md           Mermaid diagrams for both tasks
    ├── assumptions.md
    ├── tradeoffs.md
    └── production_improvements.md
```

## Installation

```bash
git clone <this-repository-url>
cd opsflo-ai-developer-assignment

python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt      # both tasks; or install from each task's own requirements.txt
```

## Environment configuration

```bash
cp task-1-maintenance-agent/.env.example .env
# edit .env and set GEMINI_API_KEY (free key: https://aistudio.google.com/apikey)
```

Both tasks read the repository-root `.env`; a task-level `.env` also works. `.env` is git-ignored.

| Variable | Default | Used by |
|---|---|---|
| `GEMINI_API_KEY` | none (required for LLM features) | both |
| `GEMINI_MODEL` | `gemini-3.5-flash-lite` | both |
| `EMBEDDING_MODEL`, `CHUNK_SIZE`, `CHUNK_OVERLAP`, `TOP_K`, `MIN_RELEVANCE` | `bge-small-en-v1.5`, 600, 100, 4, 0.6 | Task 4 |

## How to run

**Task 1**

```bash
cd task-1-maintenance-agent
python main.py -c "The motor is overheating and producing a burning smell."
python main.py -f sample_inputs/complaints.txt          # batch of 14 test complaints
python main.py --list --priority High                   # read back from SQLite
python main.py                                          # interactive mode
```

**Task 4**

```bash
cd task-4-rag-assistant
python main.py ingest                                   # build the vector DB (downloads the model on first run)
python main.py ask "What should I do if the conveyor belt starts vibrating?"
python main.py ask "Who invented the telephone?"        # refused: not in the documents
python main.py eval                                     # all 15 test questions -> sample_outputs/
python main.py chat                                     # interactive mode
```

Each task's README covers every option, the design decisions and the results in detail.

## Sample inputs and outputs

Every sample output was produced by a real run against Gemini:

| Task | Inputs | Outputs |
|---|---|---|
| 1 | [`complaints.txt`](task-1-maintenance-agent/sample_inputs/complaints.txt): 9 normal + 5 edge cases | [`llm_results.json`](task-1-maintenance-agent/sample_outputs/llm_results.json), [`rule_based_results.json`](task-1-maintenance-agent/sample_outputs/rule_based_results.json) (baseline), [`console_output.txt`](task-1-maintenance-agent/sample_outputs/console_output.txt), [`db_query_high_priority.txt`](task-1-maintenance-agent/sample_outputs/db_query_high_priority.txt) |
| 4 | [`questions.txt`](task-4-rag-assistant/sample_inputs/questions.txt): 11 supported, 1 on-topic but unanswerable, 3 out-of-scope | [`rag_results_readable.txt`](task-4-rag-assistant/sample_outputs/rag_results_readable.txt) (chunks + scores + answers), [`rag_results.json`](task-4-rag-assistant/sample_outputs/rag_results.json), [`retrieval_logs_sample.jsonl`](task-4-rag-assistant/sample_outputs/retrieval_logs_sample.jsonl) |

Example (Task 1):

```json
{
    "complaint": "Motor wiring is damaged",
    "category": "Electrical",
    "priority": "High",
    "reason": "Damaged motor wiring poses a serious safety and operational hazard, warranting high priority.",
    "method": "llm"
}
```

Example (Task 4): the question "What should I do if the conveyor belt starts vibrating?"
- retrieves 4 chunks, the top one at score 0.83, mainly from `conveyor_belt_maintenance_manual.txt`;
- produces a cited answer: "1. Stop the conveyor and apply lockout/tagout [3]. 2. Check and adjust the belt tension …".

"Who invented the telephone?" has a best score of 0.43, below the 0.6 threshold, so it's
refused without calling the LLM.

## Testing

The tests run offline (no API key needed). Run each task's suite from inside its folder:

```bash
cd task-1-maintenance-agent && python -m pytest -q     # 21 tests
cd ../task-4-rag-assistant && python -m pytest -q      # 14 tests
```

What they cover:
- **Task 1:** rule classification, LLM fallback on errors, enum enforcement, input validation, the
  SQLite round-trip, CHECK constraints, and SQL-injection safety of the group-by.
- **Task 4:** document loading and metadata, chunk size and unique IDs, index reuse and rebuild,
  the relevance gate (out-of-scope questions never reach the LLM), not-in-context detection, LLM
  failure handling, JSONL logging, and citation parsing.

For an end-to-end check with the real LLM, use `python main.py -f sample_inputs/complaints.txt`
(Task 1) and `python main.py eval` (Task 4).

## Architecture

- **Task 1:** complaint → validation → Gemini structured output (or rule fallback) → Pydantic
  `ComplaintRecord` → JSON → SQLite.
- **Task 4:** documents → chunks → embeddings → ChromaDB, then question → top-k retrieval →
  relevance gate → grounded Gemini answer → display and JSONL log.

Full diagrams are in [`documentation/architecture.md`](documentation/architecture.md).

## Assumptions, trade-offs and production improvements

- [`documentation/assumptions.md`](documentation/assumptions.md)
- [`documentation/tradeoffs.md`](documentation/tradeoffs.md)
- [`documentation/production_improvements.md`](documentation/production_improvements.md)

Short version of what I'd do for production:
- **Task 1:** move to PostgreSQL, add human approval for High-priority tickets, a confidence score,
  and CMMS work-order creation.
- **Task 4:** hybrid search with re-ranking, PDF/OCR ingestion, document versioning, and an
  automated RAG evaluation such as RAGAS.
- **Both:** authentication, monitoring, and a CI evaluation gate.
