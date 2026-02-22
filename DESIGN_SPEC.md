# Technical Design Specification
# AI-Powered Learning Path Generator

**Version:** 1.0.0  
**Author:** Khanh Tran
**Date:** 2026-02-19  

---

## Table of Contents

1. [System Overview](#1-system-overview)
2. [Database Design](#2-database-design)
3. [CAG Design](#3-cag-design)
4. [RAG Design](#4-rag-design)
5. [Workflow Design](#5-workflow-design-agno)
6. [API Design](#6-api-design)
7. [Prompt Template System](#7-prompt-template-system)
8. [Testing Strategy](#8-testing-strategy)
9. [Git Workflow](#9-git-workflow)
10. [Release Strategy](#10-release-strategy)
11. [AI Tool Usage Documentation](#11-ai-tool-usage-documentation)

---

## 1. System Overview

### 1.1 Problem Statement

Learners struggle to construct effective, personalized learning paths from the overwhelming
landscape of available resources. Generic recommendations ignore individual constraints
(available time, budget, preferred format, current skill level) and tone preferences.

This system demonstrates an **AI-first backend architecture** that:

- Accepts a learner's free-text goal and structured parameters
- Semantically resolves their intent against a structured reference database (CAG)
- Retrieves contextually relevant knowledge documents via vector search (RAG)
- Constructs a fully DB-driven, template-based prompt
- Executes a multi-step Agno workflow with conditional routing
- Streams the resulting personalized learning path via SSE

This architecture serves as a reusable pattern for any domain requiring
intent-driven, context-augmented LLM generation.

---

### 1.2 Architecture Diagram

```
┌──────────────────────────────────────────────────────────────────────┐
│                          CLIENT                                       │
│              POST /api/v1/generate  (JSON body)                      │
│              Accept: text/event-stream                               │
└────────────────────────────┬─────────────────────────────────────────┘
                             │ HTTPS / SSE
                             ▼
┌──────────────────────────────────────────────────────────────────────┐
│                        FASTAPI LAYER                                  │
│  ┌─────────────────────────────────────────────────────────────┐    │
│  │  POST /api/v1/generate                                       │    │
│  │  - Request validation (Pydantic)                            │    │
│  │  - Auth (API key header)                                    │    │
│  │  - Dependency injection: DB session, services               │    │
│  │  - Delegates to WorkflowOrchestrator                        │    │
│  │  - StreamingResponse (SSE)                                  │    │
│  └──────────────────────────┬──────────────────────────────────┘    │
└─────────────────────────────┼────────────────────────────────────────┘
                              │
                              ▼
┌──────────────────────────────────────────────────────────────────────┐
│                     AGNO WORKFLOW ENGINE                              │
│                                                                       │
│  Step 1: IntakeValidationStep                                        │
│      │                                                               │
│      ▼                                                               │
│  Step 2: CAGSemanticMatchStep  ◄──── pgvector (reference tables)    │
│      │                                                               │
│      ├── low confidence? ──► FallbackRoutingStep                    │
│      │                                                               │
│      ▼                                                               │
│  Step 3: RAGRetrievalStep  ◄──────── pgvector (knowledge_documents) │
│      │                                                               │
│      ▼                                                               │
│  Step 4: PromptConstructionStep ◄─── DB prompt_templates            │
│      │                                                               │
│      ▼                                                               │
│  Step 5: LLMGenerationStep  ◄──────── OpenAI API                   │
│      │                                                               │
│      ▼                                                               │
│  Step 6: PostProcessingStep ──────── SSE token stream ──► Client   │
└──────────────────────────────────────────────────────────────────────┘
                              │
          ┌───────────────────┼───────────────────┐
          ▼                   ▼                   ▼
┌──────────────────┐ ┌─────────────────┐ ┌──────────────────┐
│   PostgreSQL     │ │   pgvector      │ │   OpenAI API     │
│   (SQLAlchemy)   │ │   Extension     │ │   (Embeddings    │
│   (Alembic)      │ │   (Vector ops)  │ │    + Chat)       │
└──────────────────┘ └─────────────────┘ └──────────────────┘
```

---

### 1.3 Component Responsibilities

| Component | Responsibility |
|-----------|---------------|
| **FastAPI Layer** | HTTP interface, request validation, SSE streaming, dependency injection, auth |
| **Agno Workflow** | Orchestrates multi-step processing, manages state, handles conditional routing |
| **CAG Semantic Matcher** | Embeds user text, compares against reference table embeddings, resolves DB-driven context |
| **RAG Retriever** | Executes pgvector similarity search against knowledge_documents, returns ranked chunks |
| **Prompt Builder** | Resolves template variables from matched DB rows, assembles final prompt |
| **LLM Service** | Calls OpenAI (or compatible), yields token stream |
| **PostgreSQL / pgvector** | Persistent storage, vector similarity search |
| **Alembic** | Schema versioning, migration management |
| **Config / Core** | Settings management, logging, error handling |

---

## 2. Database Design

### 2.1 Schema Overview

```
┌─────────────────────────────────────────────────────────────────────┐
│                     REFERENCE TABLES                                │
│  (Static / seeded — drive prompt construction and routing)          │
│                                                                     │
│  prompt_templates     tone_profiles      goal_types                 │
│  content_constraints  routing_rules                                 │
└─────────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────────┐
│                      CORE TABLES                                    │
│  (Runtime data — submissions, workflow state, results)              │
│                                                                     │
│  submissions          workflow_runs      semantic_cache             │
│  knowledge_documents                                                │
└─────────────────────────────────────────────────────────────────────┘
```

---

### 2.2 Reference Tables

#### `goal_types`
Defines the taxonomy of learning goals the system understands.

```sql
CREATE TABLE goal_types (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    code        VARCHAR(64) UNIQUE NOT NULL,   -- e.g. 'career_change', 'skill_upgrade'
    label       VARCHAR(128) NOT NULL,
    description TEXT NOT NULL,
    difficulty  VARCHAR(32) NOT NULL,          -- 'beginner', 'intermediate', 'advanced'
    embedding   VECTOR(1536),                  -- embedded description for CAG matching
    is_active   BOOLEAN DEFAULT TRUE,
    created_at  TIMESTAMPTZ DEFAULT NOW()
);
```

**Why it exists:** Provides a structured taxonomy that the CAG step resolves free-text input against.  
The `embedding` column enables semantic matching: "I want to switch to data science" → matched to `career_change`.

---

#### `tone_profiles`
Defines communication styles for the generated output.

```sql
CREATE TABLE tone_profiles (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    code          VARCHAR(64) UNIQUE NOT NULL,  -- 'encouraging', 'direct', 'academic'
    label         VARCHAR(128) NOT NULL,
    system_prefix TEXT NOT NULL,                -- injected into system prompt
    example_style TEXT,
    embedding     VECTOR(1536),
    is_active     BOOLEAN DEFAULT TRUE,
    created_at    TIMESTAMPTZ DEFAULT NOW()
);
```

**Why it exists:** Decouples communication style from prompt logic. Tone is resolved by semantic match or explicit user field, then injected as a template variable.

---

#### `content_constraints`
Defines learnable constraint types that modify generation behavior.

```sql
CREATE TABLE content_constraints (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    code             VARCHAR(64) UNIQUE NOT NULL,  -- 'no_paid', 'video_only', 'max_4hrs_week'
    label            VARCHAR(128) NOT NULL,
    description      TEXT NOT NULL,
    prompt_modifier  TEXT NOT NULL,   -- text injected into prompt when this constraint is active
    embedding        VECTOR(1536),
    is_active        BOOLEAN DEFAULT TRUE,
    created_at       TIMESTAMPTZ DEFAULT NOW()
);
```

**Why it exists:** Constraints are resolved semantically from user input and appended to the prompt as structured modifiers, avoiding hardcoded conditional logic in code.

---

#### `prompt_templates`
Database-driven prompt templates with named variable slots.

```sql
CREATE TABLE prompt_templates (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    code          VARCHAR(64) UNIQUE NOT NULL,
    name          VARCHAR(128) NOT NULL,
    goal_type_id  UUID REFERENCES goal_types(id),   -- NULL = universal template
    description   TEXT,
    system_prompt TEXT NOT NULL,
    user_template TEXT NOT NULL,
    -- Variable slots documentation (for validation)
    required_vars JSONB NOT NULL DEFAULT '[]',       -- ["tone", "goal_type", "constraints", "retrieved_context", "user_text"]
    version       INTEGER NOT NULL DEFAULT 1,
    is_active     BOOLEAN DEFAULT TRUE,
    created_at    TIMESTAMPTZ DEFAULT NOW(),
    updated_at    TIMESTAMPTZ DEFAULT NOW()
);
```

**Why it exists:** All prompts live in the DB — zero hardcoded prompt strings in code. Templates are versioned and goal-type specific. The `required_vars` array enforces that all slots are filled before LLM call.

---

#### `routing_rules`
Defines conditional routing logic for the workflow.

```sql
CREATE TABLE routing_rules (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    code            VARCHAR(64) UNIQUE NOT NULL,
    condition_field VARCHAR(128) NOT NULL,   -- e.g. 'goal_type.difficulty', 'cag_confidence'
    condition_op    VARCHAR(16) NOT NULL,    -- 'eq', 'lt', 'gte', 'in'
    condition_value VARCHAR(256) NOT NULL,
    action          VARCHAR(128) NOT NULL,   -- 'use_template:advanced_path', 'fallback:generic'
    priority        INTEGER NOT NULL DEFAULT 0,
    is_active       BOOLEAN DEFAULT TRUE,
    created_at      TIMESTAMPTZ DEFAULT NOW()
);
```

**Why it exists:** Routing decisions (e.g. "if CAG confidence < 0.75 → use fallback template") are data-driven and configurable without code changes.

---

### 2.3 Core Tables

#### `submissions`
Stores every incoming user request.

```sql
CREATE TABLE submissions (
    id          UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_text   TEXT NOT NULL,
    goal_type   VARCHAR(64),             -- from request or resolved
    constraints JSONB DEFAULT '[]',
    tone        VARCHAR(64),
    metadata    JSONB DEFAULT '{}',
    ip_hash     VARCHAR(64),
    status      VARCHAR(32) DEFAULT 'pending',
    created_at  TIMESTAMPTZ DEFAULT NOW()
);
```

---

#### `workflow_runs`
Tracks every workflow execution with full step-level audit trail.

```sql
CREATE TABLE workflow_runs (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    submission_id   UUID NOT NULL REFERENCES submissions(id),
    status          VARCHAR(32) DEFAULT 'running',    -- 'running', 'completed', 'failed', 'fallback'
    current_step    VARCHAR(64),
    steps_completed JSONB DEFAULT '[]',
    -- Resolved context (persisted for debugging + caching)
    resolved_goal_type_id     UUID REFERENCES goal_types(id),
    resolved_tone_id          UUID REFERENCES tone_profiles(id),
    resolved_template_id      UUID REFERENCES prompt_templates(id),
    cag_confidence            FLOAT,
    cag_matched_constraints   JSONB DEFAULT '[]',
    rag_retrieved_doc_ids     JSONB DEFAULT '[]',
    final_prompt              TEXT,                  -- assembled prompt (for audit)
    llm_response              TEXT,
    tokens_used               INTEGER,
    latency_ms                INTEGER,
    error_message             TEXT,
    started_at                TIMESTAMPTZ DEFAULT NOW(),
    completed_at              TIMESTAMPTZ
);
```

---

#### `knowledge_documents`
RAG knowledge base — chunked documents with vector embeddings.

```sql
CREATE TABLE knowledge_documents (
    id            UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title         TEXT NOT NULL,
    source_url    TEXT,
    content       TEXT NOT NULL,                 -- chunk text
    chunk_index   INTEGER NOT NULL DEFAULT 0,
    goal_type_id  UUID REFERENCES goal_types(id), -- optional scoping
    tags          JSONB DEFAULT '[]',
    embedding     VECTOR(1536) NOT NULL,
    token_count   INTEGER,
    is_active     BOOLEAN DEFAULT TRUE,
    created_at    TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX knowledge_documents_embedding_idx
    ON knowledge_documents
    USING ivfflat (embedding vector_cosine_ops)
    WITH (lists = 100);
```

---

#### `semantic_cache`
Stores previously computed CAG matches for cost efficiency and latency reduction.

```sql
CREATE TABLE semantic_cache (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    input_hash      VARCHAR(64) UNIQUE NOT NULL,   -- SHA-256 of normalized input
    input_embedding VECTOR(1536) NOT NULL,
    matched_goal_type_id    UUID REFERENCES goal_types(id),
    matched_tone_id         UUID REFERENCES tone_profiles(id),
    matched_constraint_ids  JSONB DEFAULT '[]',
    confidence      FLOAT NOT NULL,
    hit_count       INTEGER DEFAULT 1,
    created_at      TIMESTAMPTZ DEFAULT NOW(),
    last_hit_at     TIMESTAMPTZ DEFAULT NOW()
);

CREATE INDEX semantic_cache_embedding_idx
    ON semantic_cache
    USING ivfflat (input_embedding vector_cosine_ops)
    WITH (lists = 50);
```

---

### 2.4 Entity Relationship Summary

```
goal_types ─────────────────────────────────────┐
    │                                           │
    ├──< knowledge_documents                   │
    ├──< prompt_templates                      │
    └──< workflow_runs (resolved_goal_type_id) │
                                               │
tone_profiles ──────────────────────────────────┤
    └──< workflow_runs (resolved_tone_id)      │
                                               │
content_constraints ────────────────────────────┤
    └── embedded in workflow_runs.matched_constraints
                                               │
routing_rules ──────────────────────────────────┤
    └── evaluated per run                      │
                                               │
submissions ─────────────────────────────────── ┘
    └──< workflow_runs
```

---

### 2.5 Migration Strategy

All schema changes managed via **Alembic** with the following conventions:

| Convention | Rule |
|------------|------|
| File naming | `YYYYMMDD_HHMMSS_<slug>.py` |
| Up/Down | Every migration has both `upgrade()` and `downgrade()` |
| Data migrations | Separate migration files from schema migrations |
| Seeding | Seed data via separate Alembic revision (`env.py` `run_migrations_offline` safe) |
| CI gate | Migration tests run against a live test DB on every PR |

Migration execution order:
1. `0001_enable_pgvector.py` — `CREATE EXTENSION IF NOT EXISTS vector`
2. `0002_create_reference_tables.py`
3. `0003_create_core_tables.py`
4. `0004_create_indexes.py`
5. `0005_seed_reference_data.py`

---

## 3. CAG Design

### 3.1 What is CAG Here

**Cache-Augmented Generation (CAG)** in this system refers to the pattern where:

1. User free-text is embedded into a vector
2. That vector is semantically compared against **reference table rows** (goal_types, tone_profiles, content_constraints) — each row has its own pre-computed embedding
3. The best-matching rows are **resolved as structured context** that drives downstream template selection, prompt variable injection, and routing
4. The result is **cached** in `semantic_cache` so subsequent similar inputs skip embedding + DB lookup

This is distinct from RAG: CAG resolves *structured configuration* from DB rows (what kind of request is this?), while RAG retrieves *unstructured knowledge* (what do we know about this topic?).

---

### 3.2 CAG Flow

```
User Input: "I want to learn machine learning to get a job as a data scientist"
     │
     ▼
[Embed Input] ──► OpenAI text-embedding-3-small ──► VECTOR(1536)
     │
     ▼
[Check semantic_cache]
     │
     ├── HIT (cosine similarity > 0.97) ──► Return cached match, skip DB scan
     │
     └── MISS ──►
          │
          ▼
     [Query goal_types.embedding]
          SELECT *, 1 - (embedding <=> :query_vec) AS similarity
          FROM goal_types
          ORDER BY embedding <=> :query_vec
          LIMIT 3;
          ──► Best match: "career_change" (similarity: 0.92)
          │
          ▼
     [Query tone_profiles.embedding]
          ──► Best match: "encouraging" (similarity: 0.88)
          (or use explicit tone from request if provided)
          │
          ▼
     [Query content_constraints.embedding]
          ──► Match top constraints from user_text
          e.g. "free resources" → "no_paid_resources" (0.91)
          │
          ▼
     [Confidence Calculation]
          confidence = mean(top_similarity_scores)
          if confidence < ROUTING_THRESHOLD (0.72):
              → trigger FallbackRoutingStep
          │
          ▼
     [Store in semantic_cache]
          ──► For future cache hits
          │
          ▼
     [Return CAGContext]
          {
            goal_type: GoalType,
            tone: ToneProfile,
            constraints: [ContentConstraint],
            confidence: float,
            from_cache: bool
          }
```

---

### 3.3 Embedding Strategy for Reference Tables

All reference table rows are embedded at seed time (or on insert via DB trigger / application event).

- **Field embedded:** concatenation of `label + " — " + description`
- **Model:** `text-embedding-3-small` (1536 dimensions, cost-efficient)
- **Re-embedding:** triggered when `description` or `label` is updated (version flag)
- **Storage:** `embedding VECTOR(1536)` column on each reference table

---

### 3.4 Semantic Cache Design

| Aspect | Decision |
|--------|----------|
| Cache key | SHA-256 of `normalize(user_text)` (lowercased, stripped) |
| Cache hit condition | Cosine similarity > 0.97 between query embedding and cached embedding |
| Cache invalidation | TTL not used — cache is valid until reference data changes (manual flush) |
| Cache warm-up | Top-N most common queries seeded at startup |
| Cache hit tracking | `hit_count` and `last_hit_at` for analytics |

---

## 4. RAG Design

### 4.1 Document Storage

Knowledge documents are stored in `knowledge_documents` table with:
- Pre-chunked content (one row = one chunk)
- Embedding of chunk text
- Scoped by `goal_type_id` (optional — enables filtered retrieval)
- Tags for metadata filtering

**Source document types:**
- Learning resource descriptions (courses, tutorials, books)
- Skill roadmaps
- Career transition guides
- Tool/technology overviews

---

### 4.2 Chunking Strategy

| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Chunk size | 512 tokens | Balances context richness vs. embedding precision |
| Overlap | 64 tokens | Prevents information loss at chunk boundaries |
| Method | Sentence-aware splitting | Avoids cutting mid-sentence |
| Metadata | source_url, title, chunk_index, goal_type_id | Enables filtered retrieval and citation |

The chunking pipeline runs offline (seeding script), not at query time.

---

### 4.3 Embedding Strategy

| Parameter | Value |
|-----------|-------|
| Model | `text-embedding-3-small` |
| Dimensions | 1536 |
| Batch size | 100 documents per API call |
| Storage | `embedding VECTOR(1536) NOT NULL` on `knowledge_documents` |
| Index | IVFFlat with `lists=100`, `vector_cosine_ops` |

---

### 4.4 Retrieval Query

```sql
SELECT
    id, title, content, source_url, chunk_index,
    1 - (embedding <=> :query_embedding) AS similarity
FROM knowledge_documents
WHERE
    is_active = TRUE
    AND (goal_type_id = :goal_type_id OR goal_type_id IS NULL)
ORDER BY embedding <=> :query_embedding
LIMIT :top_k;
```

**Parameters:**
- `query_embedding`: embedding of the user's `user_text`
- `goal_type_id`: resolved by CAG step (filters knowledge base to relevant domain)
- `top_k`: configurable (default: 5)
- Similarity threshold: > 0.70 (chunks below threshold are excluded)

---

### 4.5 RAG Integration into Workflow

The RAG step runs **after** CAG (which resolves `goal_type_id`) and **before** prompt construction:

```
CAGSemanticMatchStep
    │ emits: goal_type_id, resolved_constraints
    ▼
RAGRetrievalStep
    │ uses: goal_type_id to scope query
    │ uses: user_text embedding for similarity
    │ returns: List[DocumentChunk] (top-k)
    ▼
PromptConstructionStep
    │ assembles: {retrieved_context} = "\n\n".join([chunk.content for chunk in chunks])
    │ injects into template variable
    ▼
LLMGenerationStep
```

---

## 5. Workflow Design (Agno)

### 5.1 Workflow Steps

The workflow is implemented as an Agno `Workflow` subclass with 6 steps, each as a `Step` subclass.

```
WorkflowState (shared mutable context passed through all steps):
{
  submission_id: UUID
  run_id: UUID
  user_text: str
  goal_type: str | None          # from request
  constraints: list[str]
  tone: str | None
  
  # Populated by steps:
  user_embedding: list[float]
  cag_context: CAGContext
  retrieved_chunks: list[DocumentChunk]
  assembled_prompt: AssembledPrompt
  llm_response_stream: AsyncGenerator
  final_response: str
  tokens_used: int
}
```

---

### 5.2 Step Definitions

#### Step 1: `IntakeValidationStep`

**Responsibility:** Sanitize and validate input, create DB records, embed user_text.

```
Input:  GenerateRequest (user_text, goal_type, constraints, tone)
Output: WorkflowState with submission_id, run_id, user_embedding
```

Actions:
1. Validate `user_text` length (min 10, max 2000 chars)
2. Validate `goal_type` against allowed enum values (or leave as None for CAG resolution)
3. Sanitize input (strip injection patterns, normalize whitespace)
4. Create `submissions` record in DB
5. Create `workflow_runs` record in DB (status: 'running')
6. Embed `user_text` via OpenAI → store in `WorkflowState.user_embedding`

Failure mode: Returns `HTTP 422` before workflow starts (validation errors propagated before streaming begins).

---

#### Step 2: `CAGSemanticMatchStep`

**Responsibility:** Resolve free-text intent to structured DB rows via semantic matching.

```
Input:  WorkflowState.user_embedding, WorkflowState.goal_type (optional)
Output: WorkflowState.cag_context (CAGContext)
```

Actions:
1. Check `semantic_cache` for near-identical query (cosine sim > 0.97)
   - HIT: return cached CAGContext, skip steps 2b–2e
2. Query `goal_types` table: top-3 cosine matches
3. Query `tone_profiles` table: top-1 cosine match (or use explicit `tone` from request)
4. Query `content_constraints` table: top-k cosine matches from user_text
5. Calculate `confidence` = weighted mean of top similarities
6. **Routing Decision:**
   - if `confidence < settings.CAG_CONFIDENCE_THRESHOLD` (0.72):
     → set `cag_context.use_fallback = True`
     → load `routing_rules` where `condition_field='cag_confidence'` and `action LIKE 'fallback:%'`
7. Store result in `semantic_cache`
8. Update `workflow_runs.cag_confidence`

---

#### Step 3: `RAGRetrievalStep`

**Responsibility:** Retrieve relevant knowledge chunks from vector store.

```
Input:  WorkflowState.user_embedding, WorkflowState.cag_context.goal_type_id
Output: WorkflowState.retrieved_chunks
```

Actions:
1. Execute pgvector cosine similarity query against `knowledge_documents`
   - Scoped by `goal_type_id` from CAG result
   - `top_k = settings.RAG_TOP_K` (default: 5)
   - Filter: `similarity > settings.RAG_SIMILARITY_THRESHOLD` (default: 0.70)
2. If `len(chunks) < settings.RAG_MIN_CHUNKS` (default: 2):
   - Re-query without `goal_type_id` scope (broader fallback)
3. Rank chunks by similarity, deduplicate overlapping content
4. Update `workflow_runs.rag_retrieved_doc_ids`

---

#### Step 4: `PromptConstructionStep`

**Responsibility:** Assemble the final prompt from DB template + resolved variables.

```
Input:  WorkflowState.cag_context, WorkflowState.retrieved_chunks, WorkflowState.user_text
Output: WorkflowState.assembled_prompt
```

Actions:
1. Load `prompt_templates` row:
   - Query: `WHERE goal_type_id = :resolved_goal_type_id AND is_active = TRUE`
   - Fallback: `WHERE goal_type_id IS NULL AND is_active = TRUE` (universal template)
   - If `cag_context.use_fallback = True`: load template with `code = 'generic_learning_path'`
2. Load additional routing-based template override via `routing_rules`:
   - e.g. if `goal_type.difficulty == 'advanced'` → use `code = 'advanced_path_template'`
3. Resolve template variables:
   - `{tone}` ← `cag_context.tone.system_prefix`
   - `{goal_type}` ← `cag_context.goal_type.label`
   - `{constraints}` ← `"\n".join([c.prompt_modifier for c in cag_context.constraints])`
   - `{retrieved_context}` ← `"\n\n---\n\n".join([chunk.content for chunk in retrieved_chunks])`
   - `{user_text}` ← `user_text`
4. Validate all `required_vars` are filled (raise `PromptConstructionError` if not)
5. Store assembled prompt in `workflow_runs.final_prompt`

---

#### Step 5: `LLMGenerationStep`

**Responsibility:** Call the LLM, yield token stream.

```
Input:  WorkflowState.assembled_prompt
Output: WorkflowState.llm_response_stream (AsyncGenerator[str, None])
```

Actions:
1. Call `openai.chat.completions.create(..., stream=True)`
2. Parameters:
   - `model = settings.LLM_MODEL` (e.g. `gpt-4o-mini`)
   - `temperature = settings.LLM_TEMPERATURE` (default: 0.7)
   - `max_tokens = settings.LLM_MAX_TOKENS` (default: 2048)
   - `messages = [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_template}]`
3. Track `tokens_used` from stream final chunk usage object
4. On error: retry once with exponential backoff, then raise `LLMGenerationError`

---

#### Step 6: `PostProcessingStep`

**Responsibility:** Stream tokens to client via SSE, finalize DB records.

```
Input:  WorkflowState.llm_response_stream, WorkflowState.run_id
Output: SSE token stream to client, finalized workflow_runs record
```

Actions:
1. Yield SSE events for each token: `data: {"type": "token", "content": "<token>"}\n\n`
2. Accumulate full response in memory
3. On stream completion:
   - Yield SSE final event: `data: {"type": "done", "summary": {...}}\n\n`
   - Update `workflow_runs`: `status='completed'`, `llm_response`, `tokens_used`, `latency_ms`, `completed_at`
4. On error:
   - Yield SSE error event: `data: {"type": "error", "message": "<msg>"}\n\n`
   - Update `workflow_runs`: `status='failed'`, `error_message`

---

### 5.3 Workflow Flow Diagram

```
START
  │
  ▼
┌─────────────────────────────────────────┐
│  Step 1: IntakeValidationStep           │
│  - Validate input                       │
│  - Create DB records                   │
│  - Embed user_text                      │
└────────────────────┬────────────────────┘
                     │ ✓ valid
                     ▼
┌─────────────────────────────────────────┐
│  Step 2: CAGSemanticMatchStep           │
│  - Check semantic cache                 │
│  - Match goal_type (pgvector)          │
│  - Match tone (pgvector)               │
│  - Match constraints (pgvector)        │
│  - Calculate confidence                 │
└────────────────────┬────────────────────┘
                     │
         ┌───────────┴───────────┐
         │ confidence ≥ 0.72     │ confidence < 0.72
         ▼                       ▼
   [Normal Path]         [Fallback Path]
         │                       │
         │           ┌───────────┴──────────────┐
         │           │  FallbackRouting          │
         │           │  - Load generic template  │
         │           │  - Use broadest goal type │
         │           └───────────┬──────────────┘
         └───────────┬───────────┘
                     │
                     ▼
┌─────────────────────────────────────────┐
│  Step 3: RAGRetrievalStep               │
│  - Cosine similarity search            │
│  - Scope by goal_type_id               │
│  - Rank + deduplicate chunks           │
└────────────────────┬────────────────────┘
                     │
         ┌───────────┴───────────┐
         │ chunks ≥ min_chunks   │ chunks < min_chunks
         ▼                       ▼
   [Use scoped results]   [Re-query unscoped]
         └───────────┬───────────┘
                     │
                     ▼
┌─────────────────────────────────────────┐
│  Step 4: PromptConstructionStep         │
│  - Load template from DB               │
│  - Apply routing_rules overrides       │
│  - Resolve all template variables      │
│  - Validate required_vars              │
└────────────────────┬────────────────────┘
                     │
         ┌───────────┴────────────────┐
         │ goal_type.difficulty       │
         │  == 'advanced'?            │
         ▼                            ▼
   [advanced_path_template]   [standard_path_template]
         └───────────┬────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────┐
│  Step 5: LLMGenerationStep              │
│  - Call OpenAI (stream=True)           │
│  - Yield token AsyncGenerator          │
└────────────────────┬────────────────────┘
                     │
                     ▼
┌─────────────────────────────────────────┐
│  Step 6: PostProcessingStep             │
│  - Stream SSE tokens to client         │
│  - Yield final summary event           │
│  - Update workflow_runs record         │
└────────────────────┬────────────────────┘
                     │
                    END
```

---

## 6. API Design

### 6.1 Endpoint

```
POST /api/v1/generate
Content-Type: application/json
Accept: text/event-stream
X-API-Key: <api_key>
```

### 6.2 Request Schema

```json
{
  "user_text": "I want to transition to a data science career. I only have evenings free and prefer free resources.",
  "goal_type": "career_change",
  "constraints": ["no_paid_resources", "max_4hrs_week"],
  "tone": "encouraging",
  "metadata": {
    "current_level": "intermediate",
    "target_timeline_months": 6
  }
}
```

**Field Definitions:**

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| `user_text` | `string` | Yes | Free-text learning goal (10–2000 chars) |
| `goal_type` | `enum\|null` | No | One of: `career_change`, `skill_upgrade`, `project_based`, `certification`, `exploration`. If null, resolved by CAG. |
| `constraints` | `string[]` | No | Constraint codes (validated against DB). Empty = no constraints. |
| `tone` | `enum\|null` | No | One of: `encouraging`, `direct`, `academic`, `coaching`. If null, resolved by CAG. |
| `metadata` | `object` | No | Arbitrary structured context passed through to workflow |

**Validation Rules:**
- `user_text`: min 10 chars, max 2000 chars, sanitized (no prompt injection patterns)
- `goal_type`: must exist in `goal_types.code` if provided
- `constraints`: each item must exist in `content_constraints.code`
- `tone`: must exist in `tone_profiles.code` if provided

---

### 6.3 SSE Response Stream

All responses are `text/event-stream`. The stream contains a sequence of typed events.

#### Event Types

**Token event** (one per LLM output token):
```
data: {"type": "token", "content": "Here", "run_id": "uuid"}

data: {"type": "token", "content": " is", "run_id": "uuid"}
```

**Progress event** (emitted between workflow steps):
```
data: {"type": "progress", "step": "rag_retrieval", "message": "Retrieved 5 relevant resources", "run_id": "uuid"}
```

**Done event** (stream termination):
```
data: {"type": "done", "run_id": "uuid", "summary": {
  "goal_type": "career_change",
  "tone": "encouraging",
  "constraints_applied": ["no_paid_resources"],
  "rag_chunks_used": 5,
  "cag_confidence": 0.91,
  "from_cache": false,
  "tokens_used": 847,
  "latency_ms": 2341
}}
```

**Error event**:
```
data: {"type": "error", "code": "LLM_GENERATION_ERROR", "message": "Model unavailable", "run_id": "uuid"}
```

---

### 6.4 Error Codes

| HTTP Status | Error Code | Trigger |
|-------------|------------|---------|
| 422 | `VALIDATION_ERROR` | Invalid input |
| 401 | `UNAUTHORIZED` | Missing/invalid API key |
| 429 | `RATE_LIMITED` | Too many requests |
| 503 | `LLM_UNAVAILABLE` | OpenAI API down after retries |
| 500 | `WORKFLOW_ERROR` | Unhandled workflow exception |

---

### 6.5 Additional Endpoints

```
GET  /api/v1/health           # Liveness + DB connectivity check
GET  /api/v1/goal-types       # List active goal_types
GET  /api/v1/tone-profiles    # List active tone_profiles
GET  /api/v1/constraints      # List active content_constraints
GET  /api/v1/runs/{run_id}    # Retrieve a workflow run record
```

---

## 7. Prompt Template System

### 7.1 Template Structure

Templates are stored in `prompt_templates` with two fields: `system_prompt` and `user_template`.

**Example — Standard Career Change Template:**

```
system_prompt:
"You are a {tone} learning coach specializing in career transitions.
Your goal is to help the user successfully transition into their target field.
Always be specific, actionable, and realistic about timelines.
{tone_modifier}"

user_template:
"The learner wants to achieve the following goal: {goal_type}

Their specific request:
{user_text}

Constraints they must work within:
{constraints}

Relevant knowledge and resources:
{retrieved_context}

Please generate a structured, personalized learning path with:
1. A recommended sequence of topics and skills
2. Specific resources (books, courses, projects) for each stage
3. Realistic weekly time estimates
4. Milestone checkpoints
5. A motivational closing note

Format the output in clear Markdown."
```

---

### 7.2 Variable Resolution Pipeline

```
DB Template Row (raw string with {variable} placeholders)
     │
     ▼
TemplateRenderer.resolve(template, context: TemplateContext)
     │
     ├── {tone}              ← cag_context.tone.system_prefix
     ├── {tone_modifier}     ← cag_context.tone.example_style
     ├── {goal_type}         ← cag_context.goal_type.label
     ├── {constraints}       ← "\n".join([c.prompt_modifier for c in cag_context.constraints])
     │                          OR "No specific constraints." if empty
     ├── {retrieved_context} ← "\n\n---\n\n".join([c.content for c in rag_chunks])
     │                          OR "No additional context available." if empty
     └── {user_text}         ← submission.user_text
     │
     ▼
[Validation: assert all required_vars are filled]
     │
     ▼
AssembledPrompt(system_prompt: str, user_prompt: str)
```

**Design invariants:**
- No prompt string ever exists in Python source code
- All `{variable}` substitutions use Python `str.format_map()` with a safe fallback dict
- `required_vars` (stored in DB) is validated before LLM call
- Template versioning: the `version` field is incremented on update; `workflow_runs.resolved_template_id` records exactly which template version was used

---

### 7.3 Routing-Based Template Override

Routing rules can override template selection:

```
routing_rules row:
  condition_field: "goal_type.difficulty"
  condition_op:    "eq"
  condition_value: "advanced"
  action:          "use_template:advanced_path_template"
  priority:        10
```

The `PromptConstructionStep` evaluates routing rules in priority order before loading the default template.

---

## 8. Testing Strategy

### 8.1 Test Layers

```
tests/
├── unit/
│   ├── test_template_renderer.py      # Variable resolution, validation
│   ├── test_cag_matcher.py            # Confidence calculation, cache logic
│   ├── test_rag_retriever.py          # Query building, ranking, dedup
│   ├── test_prompt_builder.py         # Assembly, required_vars validation
│   ├── test_routing_rules.py          # Rule evaluation, priority ordering
│   └── test_workflow_state.py         # State transitions, immutability
│
├── integration/
│   ├── test_db_repositories.py        # Real DB, all CRUD operations
│   ├── test_cag_with_db.py            # Semantic matching against seeded data
│   ├── test_rag_with_pgvector.py      # Real vector search against test DB
│   ├── test_workflow_e2e.py           # Full workflow run (mocked LLM)
│   └── test_api_endpoint.py           # FastAPI test client, SSE response
│
├── embedding/
│   ├── test_embedding_consistency.py  # Same input → same vector (determinism)
│   ├── test_embedding_dimensions.py   # Assert 1536 dimensions
│   └── test_semantic_similarity.py    # Known-similar pairs score > threshold
│
├── streaming/
│   ├── test_sse_format.py             # Event format validation
│   ├── test_sse_error_events.py       # Error event propagation
│   └── test_sse_cancellation.py       # Client disconnect handling
│
└── migrations/
    ├── test_migration_up.py           # Alembic upgrade head on clean DB
    ├── test_migration_down.py         # Alembic downgrade base
    └── test_migration_idempotent.py   # Running upgrade twice is safe
```

---

### 8.2 Test Conventions

| Convention | Rule |
|------------|------|
| Framework | `pytest` with `pytest-asyncio` |
| DB | Test DB (`TEST_DATABASE_URL`) with Alembic migrations applied fresh per session |
| Fixtures | `conftest.py` provides: `db_session`, `test_client`, `seeded_db`, `mock_openai` |
| LLM mocking | `pytest-mock` + `respx` for OpenAI HTTP mocking |
| Vector data | Pre-computed test embeddings stored in fixtures (never call OpenAI in unit tests) |
| Coverage | Minimum 80% line coverage enforced in CI |
| Markers | `@pytest.mark.integration`, `@pytest.mark.embedding`, `@pytest.mark.slow` |

---

### 8.3 Key Test Cases

**CAG Matcher:**
- `test_known_career_change_text_resolves_correctly` — "I want to become a data scientist" → goal_type = `career_change`
- `test_low_confidence_triggers_fallback` — ambiguous text → confidence < 0.72 → `use_fallback = True`
- `test_cache_hit_skips_db_queries` — second identical query → cache hit, no pgvector query executed
- `test_explicit_tone_overrides_semantic_match` — if `tone` provided in request, don't query `tone_profiles`

**RAG Retriever:**
- `test_top_k_results_ordered_by_similarity` — assert results are sorted descending by cosine similarity
- `test_goal_type_scope_filters_results` — documents for other goal_types not returned
- `test_fallback_to_unscoped_when_insufficient_results` — if scoped returns < 2 chunks, re-query unscoped

**Workflow:**
- `test_full_workflow_happy_path` — all 6 steps complete, SSE stream contains tokens + done event
- `test_workflow_persists_run_record` — after completion, `workflow_runs` record has correct status
- `test_llm_error_yields_sse_error_event` — LLM failure produces error SSE event, not 500 HTTP
- `test_advanced_goal_type_uses_advanced_template` — routing rule applied correctly

---

## 9. Git Workflow

### 9.1 Branch Strategy

```
main          ← production-ready releases (tags: v1.0.0, v1.1.0)
  └── develop ← integration branch (all features merged here first)
        ├── feature/CAG-semantic-matcher
        ├── feature/RAG-retrieval-step
        ├── feature/SSE-streaming
        ├── fix/embedding-dimension-mismatch
        └── chore/update-alembic-version
```

### 9.2 Conventional Commits

```
feat(workflow): add CAGSemanticMatchStep with pgvector cosine search
feat(api): implement SSE streaming endpoint for /generate
feat(db): add semantic_cache table migration
fix(rag): handle insufficient chunks with unscoped fallback query
chore(deps): upgrade sqlalchemy to 2.0.36
test(cag): add embedding consistency tests
docs(spec): update API contract with error codes
refactor(prompt): extract TemplateRenderer into dedicated service
```

### 9.3 PR Process

1. Feature branch created from `develop`
2. PR opened against `develop` with:
   - Description linking to spec section
   - Test evidence (CI green)
   - Migration impact noted
3. Required checks:
   - `pytest` (all tests pass)
   - `ruff` (linting clean)
   - `mypy` (type checking clean)
   - Migration test (up + down)
4. At least 1 reviewer approval required
5. Squash merge to `develop`
6. `develop` → `main` via release PR (no squash, creates merge commit)

### 9.4 Version Tagging

- `v0.x.x` — development iterations
- `v1.0.0` — first production-ready release
- Tags created on `main` only
- Changelog auto-generated from conventional commits

---

## 10. Release Strategy

### 10.1 Dockerfile

```dockerfile
FROM python:3.12-slim

WORKDIR /app
COPY pyproject.toml .
RUN pip install --no-cache-dir .

COPY . .

# Migrations run at container startup, not build time
CMD ["sh", "-c", "alembic upgrade head && uvicorn app.main:app --host 0.0.0.0 --port 8000"]
```

### 10.2 docker-compose.yml

```yaml
services:
  api:
    build: .
    env_file: .env
    ports:
      - "8000:8000"
    depends_on:
      db:
        condition: service_healthy

  db:
    image: pgvector/pgvector:pg16
    environment:
      POSTGRES_DB: learningpath
      POSTGRES_USER: app
      POSTGRES_PASSWORD: ${DB_PASSWORD}
    volumes:
      - pgdata:/var/lib/postgresql/data
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U app -d learningpath"]
      interval: 5s
      timeout: 5s
      retries: 5

volumes:
  pgdata:
```

### 10.3 Environment Configuration

```ini
# .env.example
DATABASE_URL=postgresql+asyncpg://app:password@db:5432/learningpath
OPENAI_API_KEY=sk-...
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
LLM_MODEL=gpt-4o-mini
LLM_TEMPERATURE=0.7
LLM_MAX_TOKENS=2048
API_KEY=your-api-key-here
CAG_CONFIDENCE_THRESHOLD=0.72
RAG_TOP_K=5
RAG_SIMILARITY_THRESHOLD=0.70
RAG_MIN_CHUNKS=2
LOG_LEVEL=INFO
ENVIRONMENT=development
```

### 10.4 DB Migrations on Startup

Migrations run via `alembic upgrade head` in the container entrypoint before the API starts.
This is safe because:
- Alembic is idempotent (already-applied migrations are skipped)
- The `db` service health check ensures PostgreSQL is ready before the API container starts
- Migration history is stored in `alembic_version` table

---

## 11. AI Tool Usage Documentation

### 11.1 How Cursor Was Used

| Task | Cursor Capability Used |
|------|----------------------|
| Schema design | AI-assisted iteration on table structures, index choices |
| Workflow step design | AI co-pilot for Agno step skeleton generation |
| Test case ideation | AI-generated test case list from spec requirements |
| Prompt template design | AI-assisted variable slot identification |
| SQL query construction | AI co-pilot for pgvector cosine similarity queries |
| Type hint completion | Cursor autocomplete for SQLAlchemy + Pydantic models |
| Refactoring | AI-assisted separation of concerns review |

### 11.2 Prompt Engineering Approach

The LLM is treated as an **opinionated code reviewer** during development:

- **Architecture review prompts:** "Review this component boundary — is there any business logic leaking into the API layer?"
- **Schema review prompts:** "What indexes are missing for this query pattern?"
- **Test coverage prompts:** "What edge cases am I missing for the CAG matcher?"

All AI-generated code was reviewed for:
- Correctness of type hints
- Proper async/await usage
- SQL injection safety
- No hallucinated library APIs (verified against official docs)

### 11.3 Risks and Mitigations

| Risk | Mitigation |
|------|-----------|
| AI generates incorrect pgvector syntax | Validated against pgvector official docs |
| AI hallucinates Agno API | Agno docs referenced, step interfaces manually verified |
| AI introduces async anti-patterns | All async code reviewed for `await` correctness and connection pool safety |
| AI generates overly coupled code | Clean architecture enforced: services/ never import from api/ |
| Prompt injection via user_text | Input sanitization step in IntakeValidationStep |
| Embedding model version drift | Model pinned in config, re-embedding flagged on version change |

---

## Appendix A: Project Structure (Preview)

```
learning-path-generator/
├── alembic/
│   ├── versions/
│   │   ├── 0001_enable_pgvector.py
│   │   ├── 0002_create_reference_tables.py
│   │   ├── 0003_create_core_tables.py
│   │   ├── 0004_create_indexes.py
│   │   └── 0005_seed_reference_data.py
│   └── env.py
├── app/
│   ├── api/
│   │   ├── __init__.py
│   │   ├── deps.py               # Dependency injection
│   │   ├── routes/
│   │   │   ├── generate.py       # POST /generate (SSE)
│   │   │   └── reference.py      # GET /goal-types etc.
│   │   └── middleware.py
│   ├── core/
│   │   ├── config.py             # Settings (pydantic-settings)
│   │   ├── logging.py
│   │   ├── errors.py
│   │   └── security.py
│   ├── models/
│   │   ├── base.py
│   │   ├── reference.py          # goal_types, tone_profiles, etc.
│   │   └── core.py               # submissions, workflow_runs, etc.
│   ├── schemas/
│   │   ├── request.py            # GenerateRequest
│   │   ├── response.py           # SSEEvent types
│   │   └── internal.py           # WorkflowState, CAGContext, etc.
│   ├── repositories/
│   │   ├── base.py
│   │   ├── goal_type_repo.py
│   │   ├── tone_profile_repo.py
│   │   ├── constraint_repo.py
│   │   ├── template_repo.py
│   │   ├── routing_rule_repo.py
│   │   ├── knowledge_doc_repo.py
│   │   ├── semantic_cache_repo.py
│   │   ├── submission_repo.py
│   │   └── workflow_run_repo.py
│   ├── services/
│   │   ├── embedding_service.py   # OpenAI embedding calls
│   │   ├── cag_service.py         # Semantic matching logic
│   │   ├── rag_service.py         # RAG retrieval logic
│   │   ├── prompt_service.py      # Template loading + rendering
│   │   ├── llm_service.py         # OpenAI chat + streaming
│   │   └── routing_service.py     # Routing rule evaluation
│   ├── workflows/
│   │   ├── learning_path_workflow.py   # Agno Workflow subclass
│   │   └── steps/
│   │       ├── intake_validation.py
│   │       ├── cag_semantic_match.py
│   │       ├── rag_retrieval.py
│   │       ├── prompt_construction.py
│   │       ├── llm_generation.py
│   │       └── post_processing.py
│   ├── db/
│   │   └── session.py             # Async SQLAlchemy engine + session factory
│   └── main.py                    # FastAPI app factory
├── tests/
│   ├── conftest.py
│   ├── unit/
│   ├── integration/
│   ├── embedding/
│   ├── streaming/
│   └── migrations/
├── scripts/
│   ├── seed_knowledge_docs.py
│   └── reembed_reference_tables.py
├── .env.example
├── alembic.ini
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml
└── README.md
```

---

## Appendix B: Key Architecture Decisions & Tradeoffs

| Decision | Choice | Rationale | Tradeoff |
|----------|--------|-----------|----------|
| Async ORM | SQLAlchemy 2.0 async | Consistent async stack, no thread pool overhead | Slightly more complex session management |
| Vector DB | pgvector (PostgreSQL) | Single DB, no operational complexity of separate vector store | Lower query throughput vs. dedicated Pinecone/Weaviate at scale |
| Streaming | SSE (not WebSocket) | Simpler, HTTP-native, no stateful connection needed | Server-push only (no bidirectional) |
| Workflow Engine | Agno | Purpose-built for LLM workflows, step isolation, state management | Less battle-tested than Celery/Airflow for high volume |
| LLM | OpenAI gpt-4o-mini | Cost-efficient, fast, OpenAI-compatible interface | Vendor lock-in (mitigated by abstracted LLM service layer) |
| Embedding Model | text-embedding-3-small | 1536 dims, cost-efficient, high quality | Requires re-embedding if model changes |
| Template Storage | PostgreSQL JSONB + TEXT | DB-driven, version tracked, no deploy needed to change prompts | Slightly higher query overhead vs. file-based templates |
| Routing | DB-driven rules | Configurable without code changes | Rule evaluation adds latency (~1ms, acceptable) |

---

*End of Design Specification v1.0.0*

*This document requires approval before implementation begins.*
