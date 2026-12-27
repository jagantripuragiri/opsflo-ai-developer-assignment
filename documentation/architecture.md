# Architecture

The diagrams use Mermaid, which GitHub renders automatically.

## Task 1 – Intelligent Maintenance Agent

```mermaid
flowchart TD
    U["User: natural-language complaint<br/>CLI interactive / -c / --file"] --> V["models.normalize_complaint<br/>whitespace + 3–2000 chars"]
    V -->|invalid| X[Report and skip]
    V --> K{"GEMINI_API_KEY set<br/>and not --rules-only?"}
    K -->|yes| L["LLMClassifier<br/>ChatPromptTemplate + Gemini<br/>with_structured_output"]
    L -->|valid enums| R[ClassificationResult<br/>category, priority, reason]
    L -->|API error / invalid output| RB
    K -->|no| RB[RuleBasedClassifier<br/>weighted keyword scores<br/>severity keywords]
    RB --> R
    R --> C["ComplaintRecord (Pydantic)<br/>+ method, created_at"]
    C --> J[Structured JSON output]
    C --> DB[("SQLite<br/>maintenance_complaints<br/>CHECK constraints")]
    DB --> OK["Confirmation: stored as record N"]
    DB -.->|"--list"| Q[Filtered read-back]
```

**Modules:** `main.py` (CLI and orchestration) → `classifier.py` (uses `prompt.py`, `models.py`) →
`database.py`. Configuration comes from `config.py` / `.env`.

**Data contract:** `ComplaintRecord`

```json
{ "id": 1, "complaint": "...", "category": "Electrical|Mechanical|Sensor|Unknown",
  "priority": "Low|Medium|High", "reason": "...", "method": "llm|rule_based",
  "created_at": "2026-12-27T06:37:54Z" }
```

## Task 4 – RAG Assistant

```mermaid
flowchart LR
    subgraph Ingestion["Stage 1 – Ingestion: python main.py ingest"]
        D[documents/*.txt] --> LD[document_loader<br/>Document + metadata]
        LD --> CH["chunking<br/>RecursiveCharacterTextSplitter<br/>600 / 100"]
        CH --> FP{fingerprint<br/>changed?}
        FP -->|no| SKIP[reuse index]
        FP -->|yes| EM["embeddings<br/>bge-small-en-v1.5<br/>fastembed / ONNX"]
        EM --> VS[("ChromaDB<br/>cosine, persistent<br/>vector_db/")]
    end

    subgraph QA["Stage 2 – Question answering: ask / chat / eval"]
        Q[User question] --> QE[embed query<br/>same model]
        QE --> S[retriever<br/>top-4 similarity search]
        VS --> S
        S --> G{"any chunk<br/>score ≥ 0.6?"}
        G -->|no| REF["Refuse: out_of_scope<br/>no LLM call"]
        G -->|yes| P[llm_handler<br/>numbered context +<br/>grounding prompt]
        P --> LLM[Gemini]
        LLM --> A{fixed refusal<br/>sentence?}
        A -->|yes| NIC[not_in_context]
        A -->|no| ANS[answered<br/>+ cited sources]
    end

    REF --> OUT[Console: chunks + scores + answer]
    NIC --> OUT
    ANS --> OUT
    OUT --> LOG[("logs/retrieval_logs.jsonl")]
```

**Modules:** `main.py` (CLI and display) → `rag_pipeline.RAGAssistant`, which orchestrates
`document_loader` → `chunking` → `embeddings` → `vector_store` → `retriever` → `llm_handler`.

**Response statuses:** `answered`, `not_in_context` (the LLM found no answer in relevant chunks),
`out_of_scope` (the retrieval gate refused), `llm_error` (chunks still shown).

## Repository layout

```
opsflo-ai-developer-assignment/
├── task-1-maintenance-agent/   main.py, classifier.py, prompt.py, models.py, database.py, config.py,
│                               tests/, sample_inputs/, sample_outputs/, database/ (generated)
├── task-4-rag-assistant/       main.py, rag_pipeline.py, document_loader.py, chunking.py, embeddings.py,
│                               vector_store.py, retriever.py, llm_handler.py, config.py, documents/,
│                               tests/, sample_inputs/, sample_outputs/, vector_db/ + logs/ (generated)
└── documentation/              assumptions.md, tradeoffs.md, production_improvements.md, architecture.md
```
