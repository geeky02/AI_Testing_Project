# AI-Assisted Development Guide

**How AI (Cursor) was used to design and build this codebase — and how to
extend it with AI assistance.**

This document serves two purposes:
1. A record of how AI tooling was applied at each stage of development
2. A guide for future contributors to continue using AI effectively

---

## Overview: AI as a Force Multiplier

This codebase was built using a structured AI-first development process:

```
Human writes:    DESIGN_SPEC.md (architecture decisions, schema, workflows)
AI generates:    Implementation (all Python, migrations, Docker, tests)
Human reviews:   QC pass — verifies no deviations from spec
AI fixes:        Linter errors, import issues, architectural violations
Human validates: Run tests, verify SSE streaming, check admin UI
```

The key principle: **AI writes code; humans write decisions and verify output.**

---

## Stage 1: Design Specification (Human-led)

The design spec (`DESIGN_SPEC.md`) was written entirely by the human architect
before any code was generated. This covered:

- Problem domain and data model
- CAG and RAG architectural patterns
- The 6-step Agno workflow
- API contract (request/response shapes)
- Prompt template system
- Testing strategy
- Release approach

**Why this matters for AI code generation:**

AI-generated code is only as good as the specification it works from.
Vague specs produce vague code. The design spec served as the
"system prompt" for the coding agent — precise enough that every
generated file had a clear purpose and interface.

**Prompt used to initiate code generation:**

> "You are a senior AI systems architect and principal backend engineer.
> I have approved the DESIGN_SPEC.md. Now implement the full codebase.
> For each file: follow the clean architecture layers in the spec,
> use the exact table names and column types from the schema section,
> implement pgvector queries as specified in the CAG and RAG sections,
> and follow the non-negotiables checklist."

---

## Stage 2: Iterative Code Generation (AI-led)

Code was generated file-by-file following the project structure.
The generation order was critical:

```
1. Core layer first:  config.py, log.py, errors.py, security.py
2. DB layer:          session.py, models/*.py
3. Migrations:        alembic/versions/*.py (5 files)
4. Repository layer:  repositories/*.py
5. Service layer:     services/*.py
6. Workflow layer:    workflows/steps/*.py, workflows/learning_path_workflow.py
7. API layer:         api/deps.py, api/routes/*.py, main.py
8. Tests:             tests/**/*.py
9. Infrastructure:    Dockerfile, docker-compose.yml, pyproject.toml
```

**Key AI prompting techniques used:**

### Technique 1: Architecture Anchoring
Before generating any file, reference its layer's constraints:

> "Generate `app/repositories/knowledge_document_repository.py`.
> This is a repository layer file. It must:
> - Accept AsyncSession via constructor injection
> - Use only SQLAlchemy ORM, no raw SQL
> - Implement find_similar() using pgvector cosine_distance operator
> - Return ORM model instances, not dicts
> - Not contain any business logic"

### Technique 2: Interface-First Generation
Define the interface before the implementation:

> "The CAGService.match() method must:
> - Accept user_text: str and session: AsyncSession
> - Return a CAGContext dataclass (defined in schemas/internal.py)
> - Embed the text using EmbeddingService
> - Check semantic_cache first (use input_hash for exact, cosine for fuzzy)
> - Perform similarity queries on goal_types, tone_profiles, content_constraints
> - Store result in semantic_cache if new
> Implement this method now."

### Technique 3: Test-First Generation
Generate tests before or alongside implementation:

> "Generate unit tests for PromptService._resolve_template().
> Tests should:
> - Mock AsyncSession and all repositories
> - Use TEST_EMBEDDING_A from conftest.py
> - Cover: routing action override, fallback to goal-type template,
>   fallback to universal template, missing required vars error
> - Never call OpenAI API"

### Technique 4: Constraint Propagation
When a spec decision affects multiple files, state it explicitly:

> "The 'no_paid_resources' constraint row in content_constraints has
> prompt_modifier = 'IMPORTANT: Only recommend completely free resources...'.
> This exact text must flow through: CAGService → WorkflowState.cag_context
> → PromptService → {constraints} variable → final prompt.
> Verify this chain is intact in the existing code."

---

## Stage 3: Quality Control (Human + AI)

After generation, a structured QC pass was run:

### AI-assisted QC prompts:

**Check for hardcoded prompts:**
> "Search all Python files in app/ for any string literal longer than
> 50 characters that looks like an LLM instruction. Report file and line.
> Hardcoded prompts are not allowed — they must be in the DB."

**Check architecture violations:**
> "Check every file in app/api/ for any direct SQLAlchemy session usage
> or OpenAI client instantiation. These belong in repositories/ and
> services/ respectively. Report any violations."

**Check import cleanliness:**
> "List all imported symbols in each file and flag any that are
> imported but never used. Focus on app/services/ and app/workflows/."

**Check type coverage:**
> "Run mypy on app/ and list all missing return type annotations
> and missing parameter type annotations."

---

## How to Extend This Codebase with AI

### Adding a new reference table

1. **Write the intent** (human):
   ```
   I need a new reference table `expertise_levels` with columns:
   code, label, description, min_years_experience (int),
   prompt_modifier text, embedding vector(1536).
   It should work like goal_types.
   ```

2. **Generate the model** (AI prompt):
   > "Following the pattern in app/models/reference.py, add an
   > ExpertiseLevel ORM model for the expertise_levels table.
   > It needs a find_similar repository method and should be
   > added to CAGService's matching loop."

3. **Generate the migration** (AI prompt):
   > "Create alembic migration 0006 to add the expertise_levels table.
   > Follow the pattern in 0002_create_reference_tables.py exactly.
   > Include an IVFFlat index in 0004 style."

4. **Generate the repository** (AI prompt):
   > "Following GoalTypeRepository in app/repositories/goal_type_repository.py,
   > create ExpertiseLevelRepository with find_similar()."

5. **Validate** (human):
   > Run `alembic upgrade head` and verify the table, then run
   > `python -m scripts.reembed_reference_tables` to embed the new rows.

### Adding a new workflow step

1. **Define the step's role** (human):
   > "New step between rag_retrieval and prompt_construction:
   > PersonalizationStep that adjusts retrieved context based on
   > user's self-reported expertise (from the request metadata)."

2. **Generate the step** (AI prompt):
   > "Following the pattern in app/workflows/steps/rag_retrieval.py,
   > create app/workflows/steps/personalization.py.
   > The step receives WorkflowState, reads state.request.metadata['expertise'],
   > re-ranks state.retrieved_chunks by relevance to that expertise level,
   > and updates state.retrieved_chunks with the re-ranked list."

3. **Wire it into the workflow** (AI prompt):
   > "In app/workflows/learning_path_workflow.py, insert the
   > personalization_step between rag_retrieval_step and
   > prompt_construction_step. Add a progress SSE event for it."

### Adding a new prompt template

This requires no code — only DB changes:

1. Open Admin UI at `/admin`
2. Navigate to Prompt Templates → Create
3. Set the `{variable}` slots you need (must be in the standard variable set
   or added to PromptService's variable resolution)
4. Set `required_vars` as a JSON array
5. Add a routing rule if needed to route specific goal types to this template

---

## Cursor Rules Integration

The `.cursor/rules.md` file in this repository configures Cursor to:
- Enforce architectural boundaries in suggestions
- Prefer pgvector ORM operators over raw SQL
- Always use structlog, never print()
- Flag hardcoded prompt strings
- Generate tests using the correct mocking patterns

When Cursor suggests code that violates these rules, the rule file
provides enough context for the AI to self-correct.

---

## AI Risk Management

| Risk | Mitigation |
|------|-----------|
| AI generates hardcoded prompts | `.cursor/rules.md` rule + QC grep |
| AI uses wrong DB pattern | Repository layer isolation + rules |
| AI calls OpenAI in tests | conftest.py mock fixtures + rules |
| AI generates non-async code | Type checker (mypy) + rules |
| AI adds business logic to routes | Architecture rules + code review |
| AI generates untested code | Always request paired test generation |
| AI drifts from spec | Re-anchor with spec section references |

---

## Recommended AI Development Workflow

```
For each new feature:

1. [ ] Human: Update DESIGN_SPEC.md with the new feature
2. [ ] AI: Generate implementation file(s) with spec reference in prompt
3. [ ] AI: Generate paired test file with spec reference in prompt
4. [ ] Human: Run tests (pytest)
5. [ ] AI: Fix any failing tests (do not modify the test assertions)
6. [ ] Human: Run linter (ruff check app/)
7. [ ] AI: Fix any lint errors
8. [ ] Human: Verify behavior matches DESIGN_SPEC.md
9. [ ] Human: Commit
```
