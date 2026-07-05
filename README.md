# Enterprise AI Assistant

A minimal but fully functional AI-powered enterprise assistant built with FastAPI.
It answers policy questions using Retrieval-Augmented Generation (RAG) over a
small internal knowledge base, and performs real business actions (creating
IT support tickets, checking ticket status, looking up employee records).

## 1. Architecture

```
Client (curl / Postman / test_client.py)
        │
        ▼
POST /ask  (FastAPI)
        │
        ▼
 ┌────────────────────┐
 │  models.py          │  Pydantic request validation + guardrails
 │  (min length, block │  (rejects empty / malicious input before
 │   patterns, etc.)   │   it reaches any logic)
 └─────────┬───────────┘
           ▼
 ┌────────────────────┐
 │  intent.py          │  Rule-based router: decides whether this is
 │                     │  a business action or a knowledge question
 └─────────┬───────────┘
           │
   ┌───────┼────────────────────┬─────────────────────┐
   ▼       ▼                    ▼                      ▼
create_    check_ticket_     fetch_employee        rag_qa
ticket()   status()          ()                      │
   │            │                │                    ▼
   └────────────┴────────────────┘          ┌───────────────────┐
   actions.py (mock DB: employees.json,     │  rag.py             │
   in-memory tickets dict)                  │  TF-IDF retrieval    │
                                             │  over policy .txt    │
                                             │  files (chunked by   │
                                             │  paragraph)          │
                                             └─────────┬───────────┘
                                                        ▼
                                             ┌───────────────────┐
                                             │  llm.py             │
                                             │  Claude API call     │
                                             │  with graceful       │
                                             │  fallback if no key  │
                                             │  / call fails        │
                                             └───────────────────┘
```

### Files
| File | Responsibility |
|---|---|
| `app/main.py` | FastAPI app, `/ask` endpoint, top-level error handling |
| `app/models.py` | Pydantic schemas + input validation / guardrails |
| `app/intent.py` | Keyword/regex-based intent classification |
| `app/actions.py` | Business actions: create ticket, check ticket, fetch employee (mock data) |
| `app/rag.py` | TF-IDF document chunking + retrieval (the RAG layer) |
| `app/llm.py` | Claude API wrapper with extractive fallback |
| `app/data/policies/*.txt` | Mock knowledge base (leave, IT support, expense policies) |
| `app/data/employees.json` | Mock employee directory |
| `test_client.py` | Scripted demo calls (the two required test inputs + extras) |

## 2. Setup & Run

```bash
pip install -r requirements.txt

# optional - enables real LLM-generated answers instead of extractive fallback
export ANTHROPIC_API_KEY="sk-ant-..."

uvicorn app.main:app --reload --port 8000
```

In another terminal:
```bash
python test_client.py
```

or manually:
```bash
curl -X POST http://localhost:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"question": "How many casual leave days am I entitled to per year?"}'
```

## 3. The Business Action

The assistant supports **three** simulated business actions (only one was
required):
1. **Create IT support ticket** - triggered by phrases like "not working",
   "broken", "reset my password", etc. Extracts urgency and employee ID if
   present, logs a ticket with a generated ID, and returns a confirmation.
2. **Check ticket status** - look up a previously created ticket by ID.
3. **Fetch employee info** - look up mock HR records (leave balance,
   manager, department) by employee ID.

Everything else is routed to RAG-based Q&A over the policy documents.

## 4. The Required Engineering Improvement: Retrieval-Augmented Generation (RAG)

**Naive baseline this replaces:** either (a) stuff every policy document into
every prompt regardless of relevance, which wastes tokens and lets irrelevant
policy details bleed into unrelated answers, or (b) do a single hardcoded
keyword match against one file, which breaks the moment there's more than one
document or the wording doesn't match exactly.

**What was actually built (`app/rag.py`):**
- All `.txt` policy documents are loaded and chunked by paragraph at startup.
- Chunks are indexed with a TF-IDF vectorizer (scikit-learn).
- At query time, the question is vectorized and compared against every chunk
  with cosine similarity; only the top-2 chunks above a relevance threshold
  are retrieved.
- Only those chunks are injected into the LLM prompt, and the response
  includes which source document(s) were used (`sources` field) - this gives
  traceability, which matters a lot in an enterprise/compliance setting.

This keeps the prompt small and relevant regardless of how many policy
documents are added later, and it's a clean seam to later swap TF-IDF for
real embeddings + a vector DB (FAISS, pgvector, Pinecone) without touching any
other file - `retrieve_context()` is the only function the rest of the app
depends on.

### Bonus improvement also included: error handling & fallback logic
Two layers of resilience were added beyond the RAG requirement:
- **Input guardrails** (`models.py`): empty/too-short/too-long questions and a
  small set of injection-style patterns are rejected with a clean 422 before
  they reach any logic.
- **LLM fallback** (`llm.py`): if `ANTHROPIC_API_KEY` isn't set, or the API
  call throws (rate limit, network blip, bad key), the assistant doesn't
  crash - it falls back to returning the retrieved policy text directly
  (`used_llm: false` in the response tells the caller which path was used).
  This means the demo works identically with or without a live API key.

## 5. Test Inputs

**Normal business query:**
```json
{"question": "How many casual leave days am I entitled to per year?"}
```
→ Routed to RAG, retrieves the leave policy chunk, returns a grounded answer
with `sources: ["leave_policy.txt"]`.

**Challenging query (ambiguous + action + missing info):**
```json
{"question": "My laptop screen is broken, please help urgently"}
```
→ Routed to `create_ticket`. No employee ID is present in the text, so rather
than failing, the assistant still logs the ticket, marks
`needs_clarification: true`, and asks the user for their employee ID in the
response - a graceful degradation instead of a hard error.

Also demonstrated: an empty-string question is rejected at the validation
layer with HTTP 422 before any business logic runs.

## 6. Tradeoffs (see also the video)

- **Rule-based intent routing vs. LLM function-calling:** a regex/keyword
  router was chosen over an LLM-based tool-use step for speed of
  implementation and zero inference cost per request. It's less flexible with
  unusual phrasing, but the tradeoff was worth it inside a 60-minute build,
  and `intent.py` is isolated enough to swap for Claude tool-use later.
- **TF-IDF vs. embeddings for RAG:** TF-IDF needs no external model download
  or API call, so retrieval is instant and free, but it matches on lexical
  overlap rather than semantic meaning. For a handful of short policy docs
  this is plenty; at real enterprise scale (hundreds of documents, paraphrased
  questions) embeddings + a vector DB would retrieve better.
- **In-memory ticket store vs. a real database:** keeps the demo
  self-contained with no setup, but data doesn't persist across restarts -
  in production this would be Postgres/ServiceNow/Jira.
