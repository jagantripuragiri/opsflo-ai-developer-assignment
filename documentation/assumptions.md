# Assumptions

## General
- These are **local, single-user CLI applications** for demonstration. The assignment says no
  frontend is required, so there is no authentication, multi-tenancy or web layer.
- **Google Gemini** (`gemini-3.5-flash-lite` by default, configurable with `GEMINI_MODEL`) is the
  LLM for both tasks. A free AI Studio key is enough to run everything.
- Secrets live only in a `.env` file, which is git-ignored. `.env.example` files document the
  variables.
- Python 3.10 or newer. I developed and tested on Python 3.13.

## Task 1 – Intelligent Maintenance Agent
- Each complaint gets **exactly one** of the four required categories. When a complaint mentions
  several symptoms, the category of the **most likely root cause** wins.
- **Unknown** covers two cases: the complaint is too vague to identify the fault type, or it isn't
  an equipment fault at all (e.g. random text). The model is told to prefer Unknown over guessing.
- Motor overheating counts as **Electrical** unless the text points to friction or lubrication,
  following the assignment's own example ("Motor is overheating → Electrical").
- **Priority is independent of category.** It reflects safety risk, downtime, production impact
  and severity, so "the machine stopped" is High even when the category is Unknown.
- Complaints are short free text, 3–2000 characters, in English.
- The assignment's expected labels were described as illustrative, so the rubric in `prompt.py`
  is my documented interpretation. Where the LLM and a human could reasonably disagree (e.g.
  "temperature sensor not responding" as Medium or High), the model's reason is stored with the
  record.
- SQLite is enough for storage at this scale. Timestamps are stored in UTC.
- Falling back to the keyword classifier when the LLM is unavailable is better than failing.
  Each record's `method` field makes this visible.

## Task 4 – RAG Assistant
- The knowledge base is a **small set of self-written, plain-text maintenance documents** (six
  files). The assignment explicitly allows self-created documents. They're written to resemble
  real plant documentation, but the numbers in them (tolerances, intervals) are illustrative.
- **Retrieved documents are the only source of truth.** The assistant must not use the LLM's
  general knowledge, even when it would be correct. Questions outside the documents are refused.
- Questions are in English and answered one at a time, with no conversation memory.
- The relevance threshold (0.6 cosine similarity) is tuned on this corpus and question set; it's a
  configuration value, not a universal constant.
- Documents change rarely, so the index is built once and reused, and only rebuilt when the
  documents or the chunking/embedding settings change.
- Each document's first line is its title and it has a `Document type:` header line. The loader
  uses these as metadata but falls back gracefully if they're missing.
