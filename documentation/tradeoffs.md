# Trade-offs

## Shared decisions

| Decision | Alternatives considered | Why this choice | What it costs |
|---|---|---|---|
| **Gemini** (`gemini-3.5-flash-lite`) | OpenAI GPT, Claude, local Llama via Ollama | Free tier, fast, native structured output and a first-class LangChain integration (`langchain-google-genai`) | Depends on an external API (network, quota); results can vary slightly between runs |
| **LangChain** (core + integrations only) | Raw provider SDK; LlamaIndex | The assignment recommends it; prompt templates, structured output and vector-store wrappers save boilerplate, and the LLM provider can be swapped in one line | An extra abstraction layer and fast-moving package versions, so I pinned exact versions |
| **CLI** apps | FastAPI service, Streamlit UI | The assignment says a working CLI is enough; this keeps the focus on the AI logic | Not directly usable by non-technical staff |
| **Pydantic** for every boundary | Manual dict checks | One schema drives LLM structured output, validation and JSON serialisation | Small learning curve |

## Task 1 – Intelligent Maintenance Agent

| Decision | Alternatives | Reason | Cost |
|---|---|---|---|
| **LLM classification + rule-based fallback** | Rules only; LLM only; trained text classifier | The LLM handles varied wording; rules keep the app working offline or when the API fails, and give a baseline to compare against | Two code paths to maintain; the rules are weaker |
| **Structured output with Enum schema** | Ask for JSON in the prompt and `json.loads` it | The allowed values are enforced by the schema sent to the model *and* by Pydantic on the reply; no fragile parsing | Relies on the provider supporting JSON-schema output |
| **Category and priority in one LLM call** | Separate calls per field | Half the latency and cost; the model sees both decisions together | A bad reply affects both fields (mitigated by validation and fallback) |
| **Explicit priority rubric in the prompt** | Let the model judge freely | Predictable, auditable and easy to tune by editing `prompt.py` | The rubric can't anticipate every case |
| **SQLite** | PostgreSQL, MySQL | Zero setup, ships with Python, more than enough for a demo | Single writer, no network access, no roles |
| **CHECK constraints in SQL** | Rely only on app-level validation | Defence in depth: the DB itself rejects invalid labels | The enum values are duplicated in the schema (generated from the Enums to avoid drift) |
| Storing `reason` and `method` | Only the three required fields | Lets a reviewer see why a label was chosen and whether the fallback was used | Slightly more storage |

## Task 4 – RAG Assistant

| Decision | Alternatives | Reason | Cost |
|---|---|---|---|
| **Local embeddings: `bge-small-en-v1.5` via fastembed (ONNX)** | OpenAI/Gemini embedding APIs; sentence-transformers on PyTorch | Free, offline, no rate limits, a ~70 MB model with no PyTorch install; strong retrieval quality for its size | Lower quality than large hosted embedding models; ~1 minute model download on first run |
| Own small `Embeddings` adapter | `langchain_community.FastEmbedEmbeddings` | `langchain-community` is being sunset; the adapter is ~15 lines and uses the correct query vs passage embedding | A tiny bit of custom code |
| **ChromaDB** (embedded, persistent) | FAISS, Pinecone, pgvector | No server, stores text + metadata + vectors together, persists to disk, native LangChain support | Not designed for large multi-user production workloads |
| **Cosine similarity** | L2 / inner product | Scores map to an intuitive 0–1 relevance, which makes the threshold explainable | None at this scale |
| **Chunks of 600 chars, 100 overlap** | 300/50 (finer) or 1000/200 (coarser) | Fits one sub-section of 3–6 steps, so answers keep their context and each chunk stays on one topic | Very long procedures span 2–3 chunks (overlap and top-4 mitigate this) |
| **Top-k = 4** | k = 2 or k = 8 | Enough to combine sources (e.g. manual + schedule) without flooding the prompt with weak matches | Sometimes includes a loosely related chunk |
| **Relevance gate (score ≥ 0.6) before the LLM** | Prompt-only refusal | Off-topic questions are refused deterministically, with no LLM cost and no chance to hallucinate | A threshold set too high could refuse valid but oddly phrased questions; it was tuned on measured scores |
| Prompt grounding + fixed refusal sentence | Free-form "I don't know" | Lets the code detect refusals reliably (`not_in_context` status) | Depends on the model following instructions (it did in every test) |
| Numbered passages + `[n]` citations | No citations | Answers are verifiable; the pipeline reports which documents were actually cited | Slightly longer answers |
| **Fingerprinted index** (rebuild only on change) | Re-embed every run; manual rebuild only | Fast restarts, and the index can never go stale | Small manifest file to maintain |
| **JSONL logs** | Single JSON array; database | Appending never rewrites the file, and logs are easy to stream into analysis tools | Not a single valid JSON document (read it line by line) |
| Dense-only retrieval | Hybrid BM25 + dense with a re-ranker | Simpler and enough for six documents | Weaker on exact identifiers such as part numbers and error codes |
