# Cursor Rules — Learning Path Generator

These rules configure Cursor AI to understand this codebase's patterns
and generate consistent, architecture-compliant code.

---

## Project Architecture

This is a FastAPI backend with clean architecture layers. AI must
respect these boundaries in all suggestions and generated code:

```
api/          → HTTP interface only. No business logic. No direct DB access.
services/     → Business logic. Composes repositories. No HTTP knowledge.
repositories/ → DB access only. No business logic. Uses SQLAlchemy async.
workflows/    → Agno pipeline steps. Composes services. No direct HTTP/DB.
schemas/      → Pydantic / dataclass DTOs. No logic.
models/       → SQLAlchemy ORM models. No logic.
core/         → Config, logging, errors, security. No domain knowledge.
```

**Forbidden patterns:**
- No business logic in `api/` routes
- No `session.execute()` calls outside `repositories/`
- No hardcoded prompt strings in any Python file
- No `openai.` calls outside `services/embedding_service.py` and `services/llm_service.py`

---

## Code Generation Rules

### Always use async

All DB operations use `async/await` with SQLAlchemy async sessions.
Always use `AsyncSession`, never `Session`.

```python
# CORRECT
async def get_by_code(self, code: str) -> GoalType | None:
    result = await self._session.execute(...)
    return result.scalar_one_or_none()

# WRONG
def get_by_code(self, code: str) -> GoalType | None:
    return self._session.query(GoalType).filter_by(code=code).first()
```

### Type hints everywhere

Every function parameter and return type must have a type annotation.
Use Python 3.12+ syntax (`str | None`, not `Optional[str]`).

```python
# CORRECT
async def embed_text(self, text: str) -> list[float]:

# WRONG
async def embed_text(self, text):
```

### pgvector queries

Always use the `.cosine_distance()` method for similarity queries.
Never use raw SQL strings for vector operations.

```python
# CORRECT
stmt = (
    select(GoalType, (1 - GoalType.embedding.cosine_distance(embedding)).label("similarity"))
    .where(GoalType.is_active.is_(True))
    .order_by(GoalType.embedding.cosine_distance(embedding))
    .limit(top_k)
)

# WRONG
stmt = text("SELECT *, 1 - (embedding <=> :vec) FROM goal_types")
```

### Error handling

Use domain-specific exceptions from `app.core.errors`. Never raise
bare `Exception`. Always log before raising.

```python
# CORRECT
from app.core.errors import EmbeddingError
logger.error("embedding_failed", error=str(exc))
raise EmbeddingError(f"Failed to embed: {exc}") from exc

# WRONG
raise Exception("embedding failed")
```

### Logging

Use structlog via `get_logger(__name__)`. Never use `print()`.
Log structured key-value pairs, not f-strings.

```python
# CORRECT
logger.info("step_complete", run_id=str(state.run_id), chunks=len(chunks))

# WRONG
print(f"Done: {run_id}")
logger.info(f"step complete for {run_id}")
```

---

## Prompt Template Rules

- **Never** write prompt text in Python files
- All prompts live in `prompt_templates` DB table
- Use `{variable}` slots, resolved by `PromptService`
- When adding a new variable, add it to `required_vars` list on the template

---

## Test Generation Rules

When generating tests:
- Unit tests: mock all external dependencies (DB, OpenAI)
- Use pre-computed embeddings from `tests/conftest.py` (`TEST_EMBEDDING_A`)
- Never call OpenAI API in unit or integration tests
- Always use `pytest.mark.asyncio` for async test functions
- Test one behavior per test function (AAA pattern)

---

## Migration Rules

- Every schema change needs a new Alembic revision
- Always implement both `upgrade()` and `downgrade()`
- Never use `autogenerate` for Vector columns — write them manually
- Data migrations in separate files from schema migrations

---

## Admin UI Rules

- Use sqladmin `ModelView` for new models
- Always set `form_excluded_columns` to exclude `embedding` columns
- Set `can_create = False` for audit tables (workflow_runs, submissions)
- Add views to `ALL_ADMIN_VIEWS` list in `app/admin/views.py`
