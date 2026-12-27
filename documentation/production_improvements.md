# Production Improvements

What I would change to run these systems for real users in a plant.

## Shared
- **Serve as APIs:** wrap both in FastAPI services with request validation, and add a simple web
  or mobile form for shop-floor staff.
- **Authentication and access control:** SSO login and role-based permissions (operator,
  technician, supervisor). Rate limiting per user.
- **Secrets:** move from `.env` to a secret manager (AWS Secrets Manager, GCP Secret Manager or
  Vault), with key rotation.
- **LLM resilience:** a provider abstraction with a fallback model or provider, timeouts and
  exponential back-off (partly in place already), circuit breakers, and response caching for
  repeated inputs.
- **Observability:** structured logs, tracing of every LLM call (LangSmith or OpenTelemetry), and
  dashboards for latency, cost, error rate and fallback rate.
- **Evaluation in CI:** a labelled test set run on every change to prompts, models or thresholds,
  failing the build if accuracy drops.
- **Containerisation** (Docker) and CI/CD with tests, linting (ruff) and type checking (mypy).
- **Privacy:** scrub personal data such as names and phone numbers before sending text to an
  external LLM, or use a region-pinned or self-hosted model where required.

## Task 1 – Intelligent Maintenance Agent
- **Database:** PostgreSQL with migrations (Alembic), connection pooling and backups, plus extra
  columns for equipment ID, location, reporter and status (open → assigned → resolved).
- **Human in the loop:** High-priority or low-confidence classifications go to a supervisor for
  confirmation before work orders are created. Corrections are stored as labelled data.
- **Confidence and multi-label:** ask the model for a confidence score and secondary category;
  route low-confidence cases to review.
- **Agentic actions:** turn classification into real actions through tools:
  - create a work order in the CMMS (SAP PM, Maximo),
  - notify the on-call technician over SMS or Teams for High priority,
  - look up the equipment's history to spot repeat failures.
- **Learning from data:** once thousands of labelled complaints exist, fine-tune a small classifier
  (or few-shot from similar past complaints) to cut cost and latency, keeping the LLM for hard
  cases.
- **Audit logging:** an immutable log of who reported what, how it was classified, the model
  version and any human overrides.
- **Multilingual input:** support Hindi, Telugu and other languages used on the shop floor, plus
  speech-to-text for hands-free reporting.

## Task 4 – RAG Assistant
- **Better retrieval:**
  - hybrid search (BM25 + dense) for part numbers and error codes,
  - a cross-encoder re-ranker on the top 20 candidates,
  - metadata filters (equipment type, plant, document type),
  - query rewriting for follow-up questions.
- **Real document ingestion:** loaders for PDF, DOCX and scanned manuals (OCR), with table
  extraction and page numbers in citations. An incremental ingestion pipeline that re-embeds only
  changed files.
- **Document governance:** version and effective date per document, so retired procedures are
  never retrieved. Access control on documents, so users only retrieve what they're allowed to see.
- **Scalable vector store:** managed Chroma, Qdrant, Weaviate or pgvector with replication and
  backups.
- **Evaluation framework:** a golden Q&A set with retrieval metrics (hit rate, MRR) and answer
  metrics (faithfulness, answer relevance, e.g. with RAGAS). Re-tune chunk size, k and the
  threshold from those numbers instead of by hand.
- **Grounding checks:** verify after generation that every claim in the answer is supported by a
  cited chunk, and flag or block unsupported sentences.
- **Feedback loop:** thumbs up/down in the UI, logged with the retrieved chunks, to find gaps in the
  knowledge base and weak queries.
- **Conversation memory** for multi-turn troubleshooting, and **streaming** responses for a better
  user experience.
- **Log retention and PII policy** for `retrieval_logs`, shipped to central log storage instead of
  a local file.
