# Task 4 – Retrieval-Based AI Assistant (RAG)

A command-line assistant that answers maintenance questions **only from a knowledge base of
maintenance documents**. It shows and logs the exact chunks it retrieved (source file and
similarity score), cites them in the answer, and refuses questions the documents don't cover.

```
Stage 1 – ingestion (run once, re-run only when documents change)
  documents/*.txt ─► load + metadata ─► RecursiveCharacterTextSplitter ─► bge-small embeddings ─► ChromaDB

Stage 2 – question answering
  question ─► embed (same model) ─► top-k cosine search ─► relevance gate (≥ 0.6)
                                                             │ no chunk passes ─► refuse (no LLM call)
                                                             ▼
                                           numbered context + grounding prompt ─► Gemini ─► cited answer
                                                             │
                                     every query ─► logs/retrieval_logs.jsonl (chunks, scores, answer)
```

## Files

| File | Responsibility |
|---|---|
| `main.py` | CLI: `ingest`, `ask`, `chat`, `eval`, plus the console display of chunks and answer |
| `document_loader.py` | Reads `documents/*.txt\|.md` into LangChain `Document`s with metadata (source, title, doc_type, path) |
| `chunking.py` | `RecursiveCharacterTextSplitter`, adds a stable `chunk_id` per chunk |
| `embeddings.py` | LangChain `Embeddings` adapter around **fastembed** (local ONNX model) |
| `vector_store.py` | Persistent **ChromaDB** collection (cosine space); rebuilds only when documents or settings change |
| `retriever.py` | Top-k similarity search with scores; flags chunks below the threshold |
| `llm_handler.py` | Grounding prompt, numbered context formatting, Gemini call |
| `rag_pipeline.py` | `RAGAssistant`: ties the stages together, assigns a response status, writes the JSONL log |
| `config.py` | All tunables (chunk size, k, threshold, models, paths), overridable via env |
| `documents/` | Knowledge base: 6 self-written documents on different topics |
| `tests/` | 14 offline tests (fake embeddings / fake LLM) |
| `sample_inputs/questions.txt` | 15 test questions: supported, partial, unsupported |
| `sample_outputs/` | Real results from a full run (JSON and human-readable) and a sample of the log |

### Knowledge base
Six documents on separate topics, so retrieval has to choose between sources:

| Document | Type | Covers |
|---|---|---|
| `conveyor_belt_maintenance_manual.txt` | Maintenance manual | daily/weekly/monthly inspection, tension, alignment, lubrication, vibration causes |
| `electric_motor_troubleshooting_guide.txt` | Troubleshooting guide | overheating, won't start, breaker tripping, insulation testing |
| `machine_safety_lockout_tagout.txt` | Safety instruction | PPE, 7-step lockout/tagout, restart, emergency response |
| `preventive_maintenance_schedule.txt` | PM schedule | daily → annual tasks per equipment type |
| `sensor_calibration_procedure.txt` | Operating procedure | calibration steps and tolerances, missing readings, false triggering |
| `hydraulic_system_maintenance.txt` | Operating procedure | start-up/shutdown, oil and filters, hoses, pump noise |

## Setup

```bash
# from the repository root
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r task-4-rag-assistant/requirements.txt
cp task-4-rag-assistant/.env.example .env               # then put your GEMINI_API_KEY in .env
cd task-4-rag-assistant
python main.py ingest        # first run downloads the ~70 MB embedding model, then builds vector_db/
```

## Usage

```bash
python main.py ask "What should I do if the conveyor belt starts vibrating?"
python main.py ask "Who invented the telephone?"           # refused: not in the knowledge base
python main.py ask "..." --json                            # full structured response
python main.py chat                                        # interactive Q&A
python main.py eval                                        # runs sample_inputs/questions.txt -> sample_outputs/
python main.py ingest --rebuild                            # force re-embedding
python -m pytest -q                                        # run the tests
```

### Sample output

```text
QUESTION: What should I do if the conveyor belt starts vibrating?
--------------------------------------------------------------------------------------------
RETRIEVED CHUNKS
  [1] conveyor_belt_maintenance_manual.txt  (chunk 7, score 0.828, USED)
      6. Belt Vibration Unusual vibration of a conveyor belt is usually caused by one
      of the following, in order of likelihood: 6.1 Incorrect belt tension ...
  [2] conveyor_belt_maintenance_manual.txt  (chunk 1, score 0.753, USED)
      2. Daily Visual Inspection (performed by the operator at shift start) ...
  [3] conveyor_belt_maintenance_manual.txt  (chunk 8, score 0.750, USED)
      6.6 A damaged splice that "slaps" each time it passes over a pulley. Corrective
      action: stop the conveyor and apply lockout/tagout, check and adjust tension ...
  [4] preventive_maintenance_schedule.txt  (chunk 2, score 0.736, USED)
      3. Weekly Tasks - Conveyor belts: check belt tension and sag, ...
--------------------------------------------------------------------------------------------
ANSWER  [status: answered]
  1. Stop the conveyor and apply lockout/tagout [3].
  2. Check and adjust the belt tension (refer to section 3.1) [3].
  3. Check the alignment (refer to section 4.1) [3].
  4. Spin the rollers to find any seized ones [3].
  ...
  Sources: conveyor_belt_maintenance_manual.txt
```

```text
QUESTION: Who invented the telephone?
RETRIEVED CHUNKS
  [1] sensor_calibration_procedure.txt  (chunk 0, score 0.425, below threshold 0.6)
  ...
ANSWER  [status: out_of_scope]
  The knowledge base does not contain sufficient information to answer this question.
```

### Test results (`sample_outputs/rag_results_readable.txt`)

| Question | Result | Top score |
|---|---|---|
| How do I inspect a conveyor belt? | answered (conveyor manual + PM schedule) | 0.80 |
| What should I do if the conveyor belt starts vibrating? | answered (conveyor manual) | 0.83 |
| What causes unusual vibration? | answered (motor guide + conveyor manual) | 0.80 |
| How frequently should components be inspected? | answered (PM schedule) | 0.79 |
| What should I do before repairs? | answered: 7-step LOTO (safety doc) | 0.73 |
| What is the recommended procedure for sensor calibration? | answered (sensor procedure) | 0.81 |
| The motor is overheating and smells like burning… | answered (motor guide) | 0.78 |
| The temperature sensor is not displaying readings… | answered (sensor procedure) | 0.81 |
| Why is my hydraulic pump making a whining noise? | answered (hydraulic guide) | 0.83 |
| What PPE is required for hydraulic work? | answered (safety doc) | 0.77 |
| *Partial:* hose replacement interval + oil grade | answered (hydraulic guide) | 0.82 |
| *Edge:* torque spec for gearbox bolts | **not_in_context**: on-topic, but the docs don't contain it, so the LLM refused | 0.70 |
| *Unsupported:* Who invented the telephone? | **out_of_scope**: refused, no LLM call | 0.43 |
| *Unsupported:* What is the capital of France? | **out_of_scope** | 0.38 |
| *Unsupported:* How do I reset my office laptop password? | **out_of_scope** | 0.57 |

## Design decisions

### Chunking: `chunk_size=600`, `chunk_overlap=100` characters
The documents are made of numbered sections and steps of roughly 80–250 characters.
- **600 characters** holds one sub-section, i.e. 3–6 related steps. That's enough context for
  the answer to make sense, but small enough that one chunk stays about one topic, which keeps
  similarity scores sharp.
- **100 characters of overlap** (about one step) means a procedure split across a boundary still
  appears whole in at least one chunk.
- The separators are ordered `\n\n`, `\n`, `. `, ` `, so the splitter breaks at blank lines first,
  then at line ends, and only splits mid-sentence as a last resort.

The result is 49 chunks from 6 documents.

### Embeddings: `BAAI/bge-small-en-v1.5` via fastembed
- **Local and free:** it runs on CPU with ONNX Runtime, so there's no API key, per-call cost, rate
  limit or PyTorch install. Re-indexing costs nothing.
- **Good quality for its size:** 384-dimensional vectors, and one of the strongest small English
  retrieval models.
- Documents are embedded with `passage_embed` and questions with `query_embed`. Both use the same
  model, which is required for the vectors to be comparable.

### Vector DB: ChromaDB (persistent, cosine)
- It's embedded (no server) and persists to `vector_db/`, and LangChain supports it natively.
- The collection uses **cosine space**, so LangChain's relevance score equals the cosine
  similarity. That makes the threshold easy to interpret.
- A fingerprint of the chunk texts, chunk settings and embedding model is saved in
  `index_manifest.json`. Restarting skips re-embedding when nothing has changed; editing a
  document or a setting triggers a clean rebuild, so stale chunks never linger.

### Retrieval
Top-k = 4 cosine search. Each candidate is flagged `used_for_answer` only if its score is at
least `MIN_RELEVANCE` = **0.6**. I picked the threshold from measured scores:

| Question type | Top-1 score |
|---|---|
| Supported questions | 0.70 – 0.83 |
| Off-topic questions | 0.38 – 0.57 |

0.6 sits in the gap between the two ranges. Rejected candidates are still displayed and logged,
which makes tuning and explaining refusals easy.

### Grounded generation
`llm_handler.py` passes the passages as a **numbered context**, e.g. `[1] (source: file.txt)`.
The system prompt tells the model to:
- use only facts from the context, even if it knows more,
- cite passages as `[n]`,
- reply with one exact sentence when the answer isn't in the context, and
- say which part is missing when the answer is only partial.

The pipeline parses the `[n]` citations to report the source documents the answer actually used.

### Handling unsupported questions (two layers)
1. **Retrieval gate:** if no chunk reaches 0.6, the assistant refuses without calling the LLM, so
   there's no chance to hallucinate and no cost.
2. **Prompt grounding:** if chunks are on-topic but don't contain the answer, the model returns
   the fixed sentence. The pipeline detects it and labels the response `not_in_context` (see the
   torque-spec example).

### Logging
Every query appends one JSON line to `logs/retrieval_logs.jsonl` containing:
- the timestamp and question,
- the answer and its status,
- every retrieved chunk (rank, chunk_id, source, title, score, full text, `used_for_answer`),
- the cited sources,
- retrieval and generation latency, and
- the settings used.

I chose JSONL over one JSON array because appending a line never requires rewriting the file.
A copy from the sample run is in `sample_outputs/retrieval_logs_sample.jsonl`.

## Limitations
- Pure dense retrieval can miss exact-term queries such as part numbers or error codes.
  Hybrid BM25 + dense search would help.
- There's no re-ranking. Top-k sometimes includes a loosely related chunk, though the prompt
  copes with it.
- The threshold is tuned on this small corpus and would need re-tuning for a bigger or
  different one.
- Only plain-text documents are supported. PDFs, scanned manuals and tables would need extra
  loaders.
- Each question is answered on its own; there's no conversation memory for follow-ups.
