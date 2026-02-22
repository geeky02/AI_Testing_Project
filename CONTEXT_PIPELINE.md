# Context Assembly Pipeline

**How multiple backend data sources are organized into LLM context and prompts.**

This document explains the core architectural pattern of this system: how data from
PostgreSQL reference tables, vector-indexed knowledge documents, and DB-driven templates
are assembled — layer by layer — into the final prompt that reaches the LLM.

---

## The Three-Layer Pipeline

```
USER REQUEST
"I want to switch to data science, only evenings free, free resources only"
    │
    ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  LAYER 1: CAG — Reference Table Resolution                                  │
│                                                                              │
│  user_text embedding  ──pgvector──►  goal_types.embedding                  │
│                                      "career_change" (sim=0.92)             │
│                       ──pgvector──►  tone_profiles.embedding                │
│                                      "encouraging" (sim=0.88)               │
│                       ──pgvector──►  content_constraints.embedding          │
│                                      "no_paid_resources" (sim=0.91)         │
│                                      "max_4hrs_week" (sim=0.85)             │
│                                                                              │
│  PRODUCES: goal_type, tone, constraints, confidence=0.89                    │
└──────────────────────────────┬───────────────────────────────────────────────┘
                               │ goal_type_id
                               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  LAYER 2: RAG — Knowledge Document Retrieval                                │
│                                                                              │
│  user_text embedding  ──pgvector──►  knowledge_documents.embedding          │
│  + goal_type_id scope               [chunk 1] DS Career Guide (sim=0.93)   │
│                                      [chunk 2] ML Roadmap (sim=0.88)        │
│                                      [chunk 3] Free Resources (sim=0.85)    │
│                                      [chunk 4] Job Search Tips (sim=0.81)   │
│                                      [chunk 5] Python Basics (sim=0.77)     │
│                                                                              │
│  PRODUCES: retrieved_context = concatenated chunk texts                     │
└──────────────────────────────┬───────────────────────────────────────────────┘
                               │ goal_type + context + tone + constraints
                               ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│  LAYER 3: Template — Variable Resolution                                    │
│                                                                              │
│  routing_rules:  goal_type.difficulty == 'intermediate'                     │
│                  → use_template:career_change_template                      │
│                                                                              │
│  prompt_templates (career_change_template):                                 │
│  ┌────────────────────────────────────────────────────────────────────────┐ │
│  │ system_prompt:                                                          │ │
│  │   "You are {tone} career transition coach...{tone_modifier}"           │ │
│  │       └─ tone_profiles.system_prefix ─────────────────────────────┘   │ │
│  │                                                                         │ │
│  │ user_template:                                                          │ │
│  │   "Career Transition Request: {user_text}                              │ │
│  │    Goal Type: {goal_type}          ← goal_types.label                  │ │
│  │    Constraints: {constraints}      ← content_constraints.prompt_modifier│ │
│  │    Resources: {retrieved_context}  ← knowledge_documents.content       │ │
│  │    ..."                                                                 │ │
│  └────────────────────────────────────────────────────────────────────────┘ │
│                                                                              │
│  PRODUCES: AssembledPrompt(system_prompt, user_prompt)                      │
└──────────────────────────────┬───────────────────────────────────────────────┘
                               │
                               ▼
                    OpenAI chat.completions (stream=True)
                               │
                               ▼
                    SSE token stream → client
```

---

## Layer 1: CAG — Reference Table Resolution

### What it does

CAG (Cache-Augmented Generation) resolves unstructured free-text into
**structured DB configuration** by semantically matching the user's input
against pre-embedded reference table rows.

### Why this matters

Every aspect of prompt behavior (tone, goal framing, constraints) is controlled
by DB rows — not by code. Changing how "encouraging" sounds means updating
`tone_profiles.system_prefix`. No deployment needed.

### Data sources

| Table | Embedded Field | Matched Field | Prompt Contribution |
|-------|---------------|---------------|---------------------|
| `goal_types` | `label + description` | `code`, `label` | Sets `{goal_type}` variable |
| `tone_profiles` | `label + system_prefix` | `code`, `system_prefix` | Sets `{tone}` in system prompt |
| `content_constraints` | `label + description` | `prompt_modifier` | Sets `{constraints}` block |

### Semantic matching algorithm

```python
# All reference table rows have pre-computed embeddings
# (run: python -m scripts.reembed_reference_tables)

# At query time:
query_embedding = await embed("I want to switch to data science")

# pgvector cosine similarity query:
SELECT *, 1 - (embedding <=> :query_embedding) AS similarity
FROM goal_types
ORDER BY embedding <=> :query_embedding
LIMIT 3;
# → career_change (0.92), skill_upgrade (0.71), exploration (0.58)
```

### Semantic cache

To avoid redundant embedding + DB scan on repeated similar queries:

```
Hash("i want to switch to data science") → SHA-256 → check semantic_cache
If match found (cosine sim > 0.97) → return cached CAGContext
Else → run full match → store in semantic_cache
```

---

## Layer 2: RAG — Knowledge Document Retrieval

### What it does

RAG (Retrieval-Augmented Generation) enriches the prompt with **relevant
domain knowledge** retrieved via vector similarity from `knowledge_documents`.

### Why this matters

The LLM has general knowledge but not the curated, up-to-date resource lists
that domain experts maintain. RAG injects current, specific, trustworthy
content into every prompt.

### Data source structure

```sql
knowledge_documents:
  id, title, source_url,
  content TEXT,           ← chunk text (~512 tokens)
  chunk_index INTEGER,    ← position in original document
  goal_type_id UUID,      ← optional scope filter
  embedding VECTOR(1536)  ← cosine similarity target
```

### Retrieval query

```sql
SELECT title, content, source_url,
       1 - (embedding <=> :query_embedding) AS similarity
FROM knowledge_documents
WHERE is_active = TRUE
  AND (goal_type_id = :resolved_goal_type_id OR goal_type_id IS NULL)
ORDER BY embedding <=> :query_embedding
LIMIT 5;
```

The `goal_type_id` filter (provided by Layer 1) scopes retrieval to
domain-relevant documents. If fewer than 2 results are returned, the
query retries without the scope filter (unscoped fallback).

### How retrieved context is formatted

```
[Resource 1: Data Science Career Transition Guide]
Transitioning into data science from another field...
Source: https://example.com/ds-guide

---

[Resource 2: Machine Learning Roadmap for Career Changers]
Once you have Python and statistics foundations...
```

This structured format is injected verbatim into `{retrieved_context}`.

---

## Layer 3: Templates — Variable Resolution

### What it does

Every prompt string lives in `prompt_templates`. The system resolves
`{variable}` slots by substituting the outputs of Layers 1 and 2.

### Variable → Data source mapping

| Variable | Source | DB Origin |
|----------|--------|-----------|
| `{tone}` | `tone_profiles.system_prefix` | Layer 1 CAG match |
| `{tone_modifier}` | `tone_profiles.example_style` | Layer 1 CAG match |
| `{goal_type}` | `goal_types.label` | Layer 1 CAG match |
| `{constraints}` | `content_constraints.prompt_modifier` (joined) | Layer 1 CAG match |
| `{retrieved_context}` | `knowledge_documents.content` (top-k joined) | Layer 2 RAG retrieval |
| `{user_text}` | `submissions.user_text` | Direct from request |

### Template selection (routing)

Template selection is itself DB-driven via `routing_rules`:

```
routing_rules:
  condition_field='goal_type.difficulty', condition_op='eq',
  condition_value='advanced', action='use_template:advanced_path_template'
  priority=10

→ if cag_context.goal_type_difficulty == 'advanced':
      load template with code='advanced_path_template'
  elif cag_context.use_fallback:
      load template with code='generic_learning_path'
  else:
      load template scoped to goal_type_id
```

### Resolution invariants

- Every `{variable}` uses `str.format_map(SafeDict(...))` — never `str.format()`
- Missing variables return `{variable_name}` literally (never crash)
- `required_vars` list on template row is validated before LLM call
- If any required var is empty → `MissingTemplateVarsError` before calling API

---

## The ContextBundle — Full Audit Trail

The `ContextAssembler` service produces a `ContextBundle` that records:

```python
bundle.to_audit_dict() → {
    "run_id": "...",
    "cag": {
        "confidence": 0.89,
        "from_cache": False,
        "matches": [
            {"table": "goal_types", "matched_value": "career_change", "similarity": 0.92,
             "contribution_preview": "goal_type = Career Change"},
            {"table": "tone_profiles", "matched_value": "encouraging", "similarity": 0.88,
             "contribution_preview": "You are a warm, supportive..."},
            {"table": "content_constraints", "matched_value": "no_paid_resources",
             "similarity": 0.91, "contribution_preview": "IMPORTANT: Only recommend free..."}
        ]
    },
    "rag": {
        "fallback_used": False,
        "chunks": [
            {"title": "Data Science Career Guide", "similarity": 0.93, ...},
            {"title": "ML Roadmap", "similarity": 0.88, ...}
        ]
    },
    "template": {
        "code": "career_change_template",
        "version": 1,
        "routing_action": "use_template:career_change_template",
        "variable_sources": {
            "tone": {"source": "tone_profiles.system_prefix", "source_row_id": "uuid..."},
            "goal_type": {"source": "goal_types.label", "source_row_id": "uuid..."},
            "retrieved_context": {"source": "knowledge_documents.content (top-k chunks)"},
            "user_text": {"source": "submissions.user_text"}
        }
    },
    "metrics": {"total_context_tokens": 1842, "llm_tokens_used": 847}
}
```

This is stored in `workflow_runs` and visible in the Admin UI.

---

## Why This Architecture Matters (For Investors)

| Concern | Solution |
|---------|---------|
| **Auditability** | Every data source traced in ContextBundle |
| **Flexibility** | Change tone/constraints/templates via DB — no code |
| **Cost control** | Semantic cache avoids redundant embedding calls |
| **Relevance** | RAG scope filter ensures domain-specific retrieval |
| **Safety** | No user input reaches the LLM unvalidated |
| **Scalability** | pgvector IVFFlat index scales to millions of documents |
| **Observability** | Admin UI shows every run's full context trace |
