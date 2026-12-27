# Task 1 – Intelligent Maintenance Agent (Agentic AI + SQL)

A command-line agent that reads a natural-language maintenance complaint, classifies it into
**Electrical / Mechanical / Sensor / Unknown**, assigns a **Low / Medium / High** priority,
returns **validated structured JSON**, and stores the result in a **SQLite** database.

```
complaint text ──► normalise & validate ──► Gemini (structured output) ──► Pydantic validation
                                                  │ fails / no key                    │
                                                  ▼                                   ▼
                                       rule-based keyword classifier ──────► ComplaintRecord (JSON)
                                                                                      │
                                                                                      ▼
                                                                    SQLite: maintenance_complaints
```

## Files

| File | Responsibility |
|---|---|
| `main.py` | CLI entry point: interactive, single complaint, batch file, list stored records |
| `classifier.py` | `LLMClassifier` (Gemini), `RuleBasedClassifier` (keywords), `MaintenanceClassifier` (LLM with automatic fallback) |
| `prompt.py` | System prompt: category definitions and the priority rubric |
| `models.py` | Pydantic models / enums (`Category`, `Priority`, `ClassificationResult`, `ComplaintRecord`) and input validation |
| `database.py` | `ComplaintRepository`: schema creation, insert, filtered fetch, counts |
| `config.py` | Reads settings from environment / `.env` |
| `tests/` | 21 offline unit tests (the LLM is faked; no key needed) |
| `sample_inputs/complaints.txt` | 14 test complaints (9 normal, 5 edge cases) |
| `sample_outputs/` | Real outputs from a Gemini run, the rule-based baseline, and a DB query |

## Setup

```bash
# from the repository root
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r task-1-maintenance-agent/requirements.txt
cp task-1-maintenance-agent/.env.example .env           # then put your GEMINI_API_KEY in .env
cd task-1-maintenance-agent
```

You can get a free Gemini API key at <https://aistudio.google.com/apikey>. Without a key the app
still works: it logs a warning and uses the rule-based classifier.

## Usage

```bash
python main.py                                         # interactive: type complaints, 'exit' to quit
python main.py -c "The motor is overheating and producing a burning smell."
python main.py -f sample_inputs/complaints.txt -o sample_outputs/llm_results.json
python main.py --list --priority High --limit 5        # read records back from SQLite
python main.py --rules-only -c "Conveyor belt is noisy"  # offline keyword baseline
python main.py --no-store -c "..."                     # classify without saving
python -m pytest -q                                    # run the tests
```

### Sample run

```text
$ python main.py -c "Motor wiring is damaged"
{
    "id": 1,
    "complaint": "Motor wiring is damaged",
    "category": "Electrical",
    "priority": "High",
    "reason": "Damaged motor wiring poses a serious safety and operational hazard, warranting high priority.",
    "method": "llm",
    "created_at": "2026-12-27T06:37:54Z"
}
Stored as record #1 in maintenance.db
```

The required fields are `complaint`, `category` and `priority`. I added three more:
- `reason`: why the model chose those labels, which helps auditing.
- `method`: whether the LLM or the fallback rules produced the result.
- `created_at`: when the record was created.

### Results on the test set (`sample_outputs/llm_results.json`)

| Complaint | Category | Priority |
|---|---|---|
| Motor wiring is damaged | Electrical | High |
| Conveyor belt is making noise | Mechanical | Medium |
| Temperature sensor is not responding | Sensor | High |
| Machine has stopped due to overheating | Electrical | High |
| The motor is overheating and producing a burning smell. | Electrical | High |
| The pressure gauge on line 2 shows zero even though the pump is running. | Sensor | Medium |
| Main breaker keeps tripping whenever the compressor starts. | Electrical | High |
| Gearbox on the mixer is leaking oil slowly, machine still running. | Mechanical | Medium |
| There is a slight squeak from the packing station roller, not urgent. | Mechanical | Low |
| *Edge:* Something is wrong with the machine | Unknown | Medium |
| *Edge:* The machine suddenly stopped working. | Unknown | High |
| *Edge:* Proximity sensor gives false alarms and the robot arm keeps stopping mid-cycle. | Sensor | High |
| *Edge:* Please repaint the safety railing near bay 4 when convenient. | Mechanical | Low |
| *Edge:* asdf qwerty | Unknown | Low |

On the same inputs, the rule-based baseline (`sample_outputs/rule_based_results.json`) agrees on
9 of the 14 rows. Where it differs:
- "Machine has stopped due to overheating": the rules return Unknown because no fault keyword
  matches, while the LLM infers Electrical.
- "Proximity sensor … keeps stopping": the rules give Medium because "stopping" isn't a
  High-priority keyword.
- "Temperature sensor is not responding": the rules give Medium, while the LLM gives High because
  a dead sensor stops measurement.
- "Repaint the safety railing": the rules say Unknown, the LLM says Mechanical. Both are defensible.
- "asdf qwerty": the rules default to Medium, while the LLM chooses Low because there's no
  stated severity.

The first three show the LLM's advantage: it understands context, not just keywords.

## How it works

### Classification (LLM)
`LLMClassifier` builds a LangChain chain: `ChatPromptTemplate | ChatGoogleGenerativeAI.with_structured_output(ClassificationResult)`.
- `with_structured_output` sends the Pydantic model's JSON schema to Gemini. Because `category` and
  `priority` are Enums, the schema itself restricts the model to the allowed values.
- The reply is parsed back into `ClassificationResult`. Any value outside the allowed sets raises a
  validation error, so the LLM can never return an arbitrary category or priority.
- The prompt (`prompt.py`) defines each category with concrete examples. It tells the model to
  choose **Unknown rather than guess**, and resolves common ambiguities, e.g. motor overheating
  counts as Electrical unless the text points to friction.

### Priority assignment
The prompt gives an explicit rubric based on **safety risk, downtime, production impact and
severity**:

| Priority | When |
|---|---|
| High | Safety hazard (fire, smoke, sparks, shock, burning smell), equipment stopped or won't start, serious overheating, major leak, safety-sensor failure |
| Medium | Still running but degraded: reduced efficiency, worsening noise/vibration, unreliable readings |
| Low | Minor/cosmetic, slight noise, routine request, no production impact |

Priority is judged separately from category. A vague complaint like "machine stopped" is still
**High** even though its category is **Unknown**.

### Rule-based fallback
`RuleBasedClassifier` scores weighted regex keywords for each category. The highest score wins,
and a score below 2 means Unknown. Priority comes from High-severity and Low-severity keyword
lists, defaulting to Medium. It runs when:
- no API key is set,
- the API call fails (network, quota, timeout),
- the LLM output fails validation, or
- you pass `--rules-only`.

The application therefore never crashes or stores an unvalidated label, and every record states
which method produced it.

### Why an LLM over pure rules?
Workers describe the same fault in many ways ("smells like something's frying", "belt keeps
walking off the pulley"). Keyword rules can't keep up with that variety, while an LLM generalises
well. The rules stay in as a transparent, free, offline baseline and a safety net.

### SQL storage
`database.py` creates `maintenance_complaints` if it doesn't exist:

| Column | Type | Notes |
|---|---|---|
| id | INTEGER PK AUTOINCREMENT | record id |
| complaint | TEXT NOT NULL | normalised complaint text |
| category | TEXT NOT NULL | `CHECK (category IN ('Electrical','Mechanical','Sensor','Unknown'))` |
| priority | TEXT NOT NULL | `CHECK (priority IN ('Low','Medium','High'))` |
| reason | TEXT | model / rule justification |
| method | TEXT NOT NULL | `CHECK (method IN ('llm','rule_based'))` |
| created_at | DATETIME NOT NULL | UTC, ISO-8601 |

- Each operation opens a connection in a context manager: commit on success, rollback on error,
  always close.
- All values are bound with `?` parameters, never string formatting, to prevent SQL injection.
- The CHECK constraints are a second line of defence behind Pydantic.

### Input validation and error handling
- Complaints are whitespace-normalised and must be 3–2000 characters. Invalid ones are reported and skipped.
- LLM errors fall back to rules, as described above.
- If the DB write fails, the classified JSON is still printed, with a warning.

## Limitations
- An LLM is probabilistic: borderline complaints may get different labels on different runs,
  e.g. "repaint the railing" was labelled Mechanical, while Unknown would also be defensible.
- The rule baseline only knows the words in its keyword lists.
- Each complaint gets exactly one category, even when it describes several faults.
- SQLite is single-writer and local, which is fine for a demo but not for many concurrent users.

See [`../documentation/production_improvements.md`](../documentation/production_improvements.md) for what I would change in production.
