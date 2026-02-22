# AI-Powered Learning Path Generator

A production-grade backend demonstrating advanced LLM architecture patterns:
**CAG (Cache-Augmented Generation) + RAG + Agno 6-step workflow + SSE streaming**.

---

## Architecture Overview

```
POST /api/v1/generate (SSE stream)
         │
         ▼
┌─────────────────────────────────────────────────────────┐
│              AGNO WORKFLOW (6 Steps)                    │
│                                                         │
│  Step 1  IntakeValidationStep                          │
│          └─ validate + embed user_text + persist DB    │
│                                                         │
│  Step 2  CAGSemanticMatchStep                          │
│          └─ pgvector: user_text → goal_type + tone     │
│             + constraints (semantic cache check first) │
│          ├─ confidence ≥ 0.72 → normal path            │
│          └─ confidence < 0.72 → fallback template      │
│                                                         │
│  Step 3  RAGRetrievalStep                              │
│          └─ pgvector: cosine search on knowledge_docs  │
│          └─ insufficient results → unscoped fallback   │
│                                                         │
│  Step 4  PromptConstructionStep                        │
│          └─ load DB template + resolve {variables}     │
│          └─ routing_rules → template override          │
│          └─ difficulty=advanced → advanced template    │
│                                                         │
│  Step 5  LLMGenerationStep                             │
│          └─ OpenAI streaming call (stream=True)        │
│                                                         │
│  Step 6  PostProcessingStep                            │
│          └─ yield SSE tokens + done event + DB audit   │
└─────────────────────────────────────────────────────────┘
         │
         ▼
PostgreSQL + pgvector
```

---

## Tech Stack

| Component | Technology |
|-----------|-----------|
| Web Framework | FastAPI |
| Database | PostgreSQL 16 |
| Vector Extension | pgvector |
| ORM | SQLAlchemy 2.0 (async) |
| Migrations | Alembic |
| LLM | OpenAI (gpt-4o-mini) |
| Embeddings | OpenAI text-embedding-3-small |
| Workflow Engine | Agno |
| Streaming | SSE (Server-Sent Events) |
| Admin UI | sqladmin |

---

## Setup Instructions

### Prerequisites

- Python 3.12+
- PostgreSQL 16 with pgvector extension
- OpenAI API key

### Option A: Docker (Recommended)

```bash
# 1. Clone / enter directory
cd learning-path-generator

# 2. Copy and configure environment
cp .env.example .env
# Edit .env: set OPENAI_API_KEY and API_KEY

# 3. Start services (DB + API)
docker compose up --build

# 4. In a separate terminal: seed knowledge base
docker compose exec api python -m scripts.reembed_reference_tables
docker compose exec api python -m scripts.seed_knowledge_docs
```

The API is at `http://localhost:8000`.
The Admin UI is at `http://localhost:8000/admin` (username/password from `.env`).

---

### Option B: Local Development

```bash
# 1. Install dependencies
pip install -e ".[dev]"

# 2. Configure environment
cp .env.example .env
# Edit DATABASE_URL, OPENAI_API_KEY, API_KEY

# 3. Start PostgreSQL (must have pgvector extension)
#    pgvector/pgvector:pg16 Docker image works well:
docker run -d \
  -e POSTGRES_DB=learningpath \
  -e POSTGRES_USER=app \
  -e POSTGRES_PASSWORD=password \
  -p 5432:5432 \
  pgvector/pgvector:pg16

# 4. Run migrations
alembic upgrade head

# 5. Seed reference embeddings
python -m scripts.reembed_reference_tables

# 6. Seed knowledge documents
python -m scripts.seed_knowledge_docs

# 7. Start the API
uvicorn app.main:app --reload --port 8000
```

---

## Example Request

### Using curl

```bash
curl -X POST http://localhost:8000/api/v1/generate \
  -H "Content-Type: application/json" \
  -H "X-API-Key: change-me" \
  -H "Accept: text/event-stream" \
  -d '{
    "user_text": "I want to transition to a data science career. I only have evenings free and prefer free resources.",
    "goal_type": "career_change",
    "constraints": ["no_paid_resources", "max_4hrs_week"],
    "tone": "encouraging",
    "metadata": {"current_level": "intermediate", "target_timeline_months": 6}
  }'
```

### Expected SSE Response Stream

```
data: {"type":"progress","step":"intake_validation","message":"Validating input and embedding query...","run_id":"pending"}

data: {"type":"progress","step":"cag_semantic_match","message":"Matching your intent against knowledge base...","run_id":"3f9a1c2d-..."}

data: {"type":"progress","step":"cag_done","message":"Resolved goal: Career Change (confidence: 89%)","run_id":"3f9a1c2d-..."}

data: {"type":"progress","step":"rag_retrieval","message":"Retrieving relevant learning resources...","run_id":"3f9a1c2d-..."}

data: {"type":"progress","step":"rag_done","message":"Retrieved 5 resources","run_id":"3f9a1c2d-..."}

data: {"type":"progress","step":"prompt_construction","message":"Building personalized prompt from templates...","run_id":"3f9a1c2d-..."}

data: {"type":"progress","step":"llm_generation","message":"Generating your personalized learning path...","run_id":"3f9a1c2d-..."}

data: {"type":"token","content":"# ","run_id":"3f9a1c2d-..."}
data: {"type":"token","content":"Your ","run_id":"3f9a1c2d-..."}
data: {"type":"token","content":"Data ","run_id":"3f9a1c2d-..."}
... (many more token events)

data: {"type":"done","run_id":"3f9a1c2d-...","summary":{"goal_type":"career_change","tone":"encouraging","constraints_applied":["no_paid_resources","max_4hrs_week"],"rag_chunks_used":5,"cag_confidence":0.89,"cag_from_cache":false,"tokens_used":847,"latency_ms":3241,"template_code":"career_change_template"}}
```

---

## Testing Instructions

### Run all unit tests (no DB or OpenAI required)

```bash
pytest tests/unit tests/streaming tests/embedding -v
```

### Run with coverage

```bash
pytest tests/unit tests/streaming tests/embedding --cov=app --cov-report=term-missing
```

### Run integration tests (requires live DB + Alembic migrations applied)

```bash
pytest tests/integration tests/migrations -v -m integration
```

### Run all tests

```bash
pytest -v
```

---

## How CAG Works

**Cache-Augmented Generation (CAG)** resolves free-text user input into structured
DB configuration that drives all downstream decisions.

### The Problem CAG Solves

"I want to switch careers to data science and only have evenings free" is unstructured text.
The system needs to know:
- What *kind* of request is this? (`goal_type = career_change`)
- What *constraints* apply? (`content_constraints = [no_paid_resources, max_4hrs_week]`)
- What *tone* to use? (`tone = encouraging`)

### How It Works

```
1. Embed user_text → 1536-dim vector via OpenAI text-embedding-3-small

2. Check semantic_cache:
   - Query: cosine_similarity(query_embedding, cached_embedding) > 0.97
   - HIT: return cached result (avoids redundant DB scans)
   - MISS: proceed to step 3

3. pgvector cosine search on reference tables:
   SELECT *, 1 - (embedding <=> :query) AS sim
   FROM goal_types ORDER BY embedding <=> :query LIMIT 3;
   → "I want to switch careers" → career_change (sim=0.92)

4. Same for tone_profiles and content_constraints

5. Confidence = mean(top similarities)
   - ≥ 0.72 → normal path
   - < 0.72 → use fallback template + log warning

6. Store result in semantic_cache for future cache hits
```

### Why This Is Powerful

Every prompt variable is resolved from the DB, not hardcoded. Changing how
"encouraging" behaves means updating one row in `tone_profiles.system_prefix`
— no code change required.

---

## How RAG Works

**Retrieval-Augmented Generation (RAG)** enriches the prompt with relevant
knowledge documents retrieved via vector similarity search.

### Document Storage

Knowledge documents are pre-chunked (~512 tokens, 64-token overlap) and stored
with their embeddings in `knowledge_documents`. Each chunk has:
- `embedding VECTOR(1536)` — for similarity search
- `goal_type_id` — for scoped retrieval
- `content` — the actual text injected into the prompt

### Retrieval Query

```sql
SELECT title, content, source_url,
       1 - (embedding <=> :query_embedding) AS similarity
FROM knowledge_documents
WHERE is_active = TRUE
  AND (goal_type_id = :goal_type_id OR goal_type_id IS NULL)
ORDER BY embedding <=> :query_embedding
LIMIT 5;
```

The `goal_type_id` filter scopes results to the resolved goal type (from CAG).
If fewer than `RAG_MIN_CHUNKS` results are returned, the query retries without
the scope filter.

### Integration into Workflow

Retrieved chunks are injected as `{retrieved_context}` in the prompt template:

```
[Resource 1: Data Science Career Transition Guide]
Transitioning into data science from another field...

---

[Resource 2: Machine Learning Roadmap for Career Changers]
Once you have Python and statistics foundations...
```

This gives the LLM curated, domain-specific knowledge to ground its response.

---

## Workflow Explanation (6 Steps)

| Step | Name | Responsibility |
|------|------|---------------|
| 1 | IntakeValidationStep | Sanitize input, embed user_text, create DB audit records |
| 2 | CAGSemanticMatchStep | Resolve intent → goal_type + tone + constraints via pgvector |
| 3 | RAGRetrievalStep | Fetch relevant knowledge chunks via pgvector cosine search |
| 4 | PromptConstructionStep | Load DB template + resolve all {variables} |
| 5 | LLMGenerationStep | Call OpenAI chat completions with `stream=True` |
| 6 | PostProcessingStep | Yield SSE token events + finalize DB records |

### Conditional Routing

Two routing branches exist:

**CAG Confidence Branch (Step 2):**
- `confidence < 0.72` → `use_fallback = True` → `generic_learning_path` template
- `confidence ≥ 0.72` → goal-type specific template

**RAG Sufficiency Branch (Step 3):**
- `len(chunks) < 2` (scoped) → re-query without `goal_type_id` scope

**Routing Rules Branch (Step 4):**
- DB `routing_rules` evaluated against `CAGContext`
- Example: `goal_type.difficulty == 'advanced'` → `use_template:advanced_path_template`
- Rules evaluated in priority order; first match wins

---

## Project Structure

```
├── app/
│   ├── api/                    # FastAPI routes, deps, middleware
│   │   └── routes/
│   │       ├── generate.py     # POST /api/v1/generate (SSE)
│   │       └── reference.py    # GET /goal-types, /runs/{id}, /health
│   ├── core/                   # Config, logging, errors, security
│   ├── db/                     # SQLAlchemy async session factory
│   ├── models/                 # ORM models (base, reference, core, knowledge)
│   ├── repositories/           # Async CRUD + vector similarity queries
│   ├── schemas/                # Pydantic schemas (request, response, internal)
│   ├── services/               # Business logic (CAG, RAG, embedding, LLM, prompt)
│   └── workflows/              # Agno workflow + 6 step functions
│       └── steps/
├── alembic/versions/           # 5 ordered migration files
├── scripts/                    # Seeding + re-embedding utilities
├── tests/                      # unit / integration / embedding / streaming / migration
├── docker-compose.yml
├── Dockerfile
└── DESIGN_SPEC.md
```

---

## API Reference

### POST /api/v1/generate

Stream a personalized learning path.

**Headers:**
- `X-API-Key: <your-api-key>`
- `Content-Type: application/json`
- `Accept: text/event-stream`

**Request Body:**
```json
{
  "user_text": "string (10-2000 chars, required)",
  "goal_type": "career_change | skill_upgrade | project_based | certification | exploration | null",
  "constraints": ["no_paid_resources", "max_4hrs_week", "video_only", "no_math", "english_only"],
  "tone": "encouraging | direct | academic | coaching | null",
  "metadata": {}
}
```

**Response:** `text/event-stream` with events:
- `{"type": "progress", "step": "...", "message": "...", "run_id": "..."}`
- `{"type": "token", "content": "...", "run_id": "..."}`
- `{"type": "done", "run_id": "...", "summary": {...}}`
- `{"type": "error", "code": "...", "message": "...", "run_id": "..."}`

### GET /api/v1/health
Returns `{"status": "ok", "db_connected": true, "version": "1.0.0"}`

### GET /api/v1/goal-types
Returns list of active goal type definitions.

### GET /api/v1/runs/{run_id}
Returns workflow run audit record by ID.

---

## Git Workflow

```
main              ← production releases (tags: v1.0.0)
  └── develop     ← integration branch
        ├── feature/CAG-semantic-matcher
        ├── feature/RAG-retrieval
        └── fix/embedding-cache-invalidation
```

Conventional commits: `feat(workflow): add step`, `fix(cag): handle empty results`

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `DATABASE_URL` | — | Async PostgreSQL connection string |
| `OPENAI_API_KEY` | — | OpenAI API key |
| `API_KEY` | — | API authentication key |
| `LLM_MODEL` | `gpt-4o-mini` | OpenAI chat model |
| `OPENAI_EMBEDDING_MODEL` | `text-embedding-3-small` | Embedding model |
| `CAG_CONFIDENCE_THRESHOLD` | `0.72` | Below this → fallback mode |
| `CAG_CACHE_SIMILARITY_THRESHOLD` | `0.97` | Cache hit threshold |
| `RAG_TOP_K` | `5` | Max chunks to retrieve |
| `RAG_SIMILARITY_THRESHOLD` | `0.70` | Min similarity for RAG results |
| `RAG_MIN_CHUNKS` | `2` | Min chunks before fallback to unscoped |
| `ENVIRONMENT` | `development` | `development` \| `staging` \| `production` |
| `ADMIN_USERNAME` | `admin` | Admin UI login username |
| `ADMIN_SECRET_KEY` | — | Admin UI login password |
| `ADMIN_SESSION_SECRET` | — | Session signing key (min 32 chars) |

---

## Non-Negotiables Checklist

- [x] Real pgvector similarity search (no mocks)
- [x] Zero hardcoded prompts (100% DB-driven via `prompt_templates`)
- [x] Alembic migrations with up + down (5 ordered revisions)
- [x] Agno Workflow with 6 steps and conditional routing
- [x] Real SSE streaming implementation (not buffered)
- [x] Full error handling with typed SSE error events
- [x] Structured logging (structlog)
- [x] Type hints throughout
- [x] Dependency injection (FastAPI Depends)
- [x] Separation of concerns (api / services / repositories / workflows)
- [x] Test suite (unit, integration, embedding, streaming, migration)
- [x] Admin UI for all reference/core tables
- [x] Full context bundle audit trail (ContextAssembler)

---

## Admin UI

Available at `/admin` after starting the server.

| Credential | Setting |
|-----------|---------|
| Username | `ADMIN_USERNAME` (.env) |
| Password | `ADMIN_SECRET_KEY` (.env) |

### What you can manage

| Section | Tables | Capabilities |
|---------|--------|-------------|
| **Reference Data** | goal_types, tone_profiles, content_constraints | Create, Edit, Delete |
| **Reference Data** | prompt_templates | Create, Edit (full prompt text), Delete |
| **Reference Data** | routing_rules | Create, Edit (condition + action), Delete |
| **Knowledge Base** | knowledge_documents | Create chunks, Edit content, Delete |
| **Core Data** | submissions | View, Delete (read-only) |
| **Core Data** | workflow_runs | View full audit trail with ContextBundle |
| **Core Data** | semantic_cache | View hit counts and confidence scores |

**After adding new reference rows:** run `python -m scripts.reembed_reference_tables`
to compute and store embeddings for the new rows.

**After adding new knowledge documents:** the embedding is added via the
`scripts/seed_knowledge_docs.py` batch script, or manually via the OpenAI API
and a direct DB update.

---

## Context Assembly Pipeline

See `CONTEXT_PIPELINE.md` for a full explanation of how data from three
database layers is assembled into every LLM prompt:

1. **CAG Layer** — Reference table rows matched via pgvector cosine similarity
2. **RAG Layer** — Knowledge document chunks retrieved via pgvector
3. **Template Layer** — DB-stored prompt templates with variable slots resolved
   from the outputs of layers 1 and 2

Every prompt generation run stores a full `ContextBundle` (JSON) in `workflow_runs`,
tracing each variable to its exact source DB row.

---

## AI Development Methodology

See `AI_DEVELOPMENT.md` for:
- How the design spec was used to drive AI code generation
- Cursor prompting techniques for each layer of the architecture
- `.cursor/rules.md` — rules that configure Cursor for this project
- How to extend the codebase using AI-assisted development

See `AI_TESTING.md` for:
- How tests were generated from specification (not implementation)
- AI prompts for test generation at each layer
- How to use AI to analyze failures and improve coverage
- The `tests/ai_generated/` directory with example AI-generated tests
