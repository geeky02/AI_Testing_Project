"""Shared pytest fixtures."""
import asyncio
import uuid
from collections.abc import AsyncGenerator
from unittest.mock import AsyncMock, MagicMock

import pytest
import pytest_asyncio
from fastapi.testclient import TestClient
from httpx import ASGITransport, AsyncClient
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import settings
from app.db.session import get_db_session
from app.main import app
from app.schemas.internal import (
    AssembledPrompt,
    CAGContext,
    DocumentChunk,
    WorkflowState,
)


# ─── Pre-computed test embeddings ─────────────────────────────────────────────
# Deterministic, never call OpenAI in unit tests

def _make_embedding(seed: float = 0.1) -> list[float]:
    """Return a normalized 1536-dim embedding seeded with a constant."""
    dims = settings.OPENAI_EMBEDDING_DIMENSIONS
    raw = [seed + (i * 0.0001) for i in range(dims)]
    norm = sum(x**2 for x in raw) ** 0.5
    return [x / norm for x in raw]


TEST_EMBEDDING_A = _make_embedding(0.1)
TEST_EMBEDDING_B = _make_embedding(0.2)  # slightly different


# ─── Database fixtures ─────────────────────────────────────────────────────────

@pytest.fixture(scope="session")
def test_db_url() -> str:
    return settings.TEST_DATABASE_URL


@pytest_asyncio.fixture(scope="function")
async def db_session(test_db_url: str) -> AsyncGenerator[AsyncSession, None]:
    """Provide a test DB session that rolls back after each test."""
    engine = create_async_engine(test_db_url, echo=False)
    factory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)

    async with factory() as session:
        async with session.begin():
            yield session
            await session.rollback()

    await engine.dispose()


# ─── Mock service fixtures ────────────────────────────────────────────────────

@pytest.fixture
def mock_embedding_service() -> MagicMock:
    svc = MagicMock()
    svc.embed_text = AsyncMock(return_value=TEST_EMBEDDING_A)
    svc.embed_batch = AsyncMock(return_value=[TEST_EMBEDDING_A, TEST_EMBEDDING_B])
    return svc


@pytest.fixture
def mock_openai_client() -> MagicMock:
    client = MagicMock()
    # Mock streaming response
    mock_chunk = MagicMock()
    mock_chunk.choices = [MagicMock(delta=MagicMock(content="test token "))]
    mock_chunk.usage = None

    mock_final_chunk = MagicMock()
    mock_final_chunk.choices = []
    mock_final_chunk.usage = MagicMock(total_tokens=42)

    async def _mock_stream(*args, **kwargs):
        async def _gen():
            yield mock_chunk
            yield mock_final_chunk
        return _gen()

    client.chat.completions.create = AsyncMock(side_effect=_mock_stream)
    return client


# ─── Sample domain objects ─────────────────────────────────────────────────────

@pytest.fixture
def sample_cag_context() -> CAGContext:
    return CAGContext(
        goal_type_id=uuid.uuid4(),
        goal_type_code="career_change",
        goal_type_label="Career Change",
        goal_type_difficulty="intermediate",
        tone_id=uuid.uuid4(),
        tone_code="encouraging",
        tone_system_prefix="You are a warm, supportive, and motivating learning coach.",
        tone_example_style="Use encouraging phrases.",
        constraint_ids=[uuid.uuid4()],
        constraint_codes=["no_paid_resources"],
        constraint_prompt_modifiers=["Only recommend completely free resources."],
        confidence=0.89,
        use_fallback=False,
        from_cache=False,
    )


@pytest.fixture
def sample_document_chunks() -> list[DocumentChunk]:
    return [
        DocumentChunk(
            id=uuid.uuid4(),
            title="Data Science Career Guide",
            content="Start with Python fundamentals and statistics...",
            source_url="https://example.com/guide",
            chunk_index=0,
            similarity=0.92,
            goal_type_id=uuid.uuid4(),
        ),
        DocumentChunk(
            id=uuid.uuid4(),
            title="Machine Learning Roadmap",
            content="Once you have Python basics, explore scikit-learn...",
            source_url="https://example.com/roadmap",
            chunk_index=0,
            similarity=0.87,
            goal_type_id=uuid.uuid4(),
        ),
    ]


@pytest.fixture
def sample_assembled_prompt() -> AssembledPrompt:
    return AssembledPrompt(
        template_id=uuid.uuid4(),
        template_code="career_change_template",
        template_version=1,
        system_prompt="You are a warm, supportive learning coach.",
        user_prompt="Help the user with: I want to become a data scientist...",
    )


@pytest.fixture
def sample_workflow_state(
    sample_cag_context: CAGContext,
    sample_document_chunks: list[DocumentChunk],
    sample_assembled_prompt: AssembledPrompt,
) -> WorkflowState:
    return WorkflowState(
        submission_id=uuid.uuid4(),
        run_id=uuid.uuid4(),
        user_text="I want to transition to a data science career.",
        requested_goal_type="career_change",
        requested_constraints=["no_paid_resources"],
        requested_tone="encouraging",
        request_metadata={},
        user_embedding=TEST_EMBEDDING_A,
        cag_context=sample_cag_context,
        retrieved_chunks=sample_document_chunks,
        assembled_prompt=sample_assembled_prompt,
    )


# ─── FastAPI test client ──────────────────────────────────────────────────────

@pytest.fixture
def test_client() -> TestClient:
    """Sync test client (for non-streaming tests)."""
    app.dependency_overrides = {}
    return TestClient(app, raise_server_exceptions=False)


@pytest_asyncio.fixture
async def async_client() -> AsyncGenerator[AsyncClient, None]:
    """Async test client for SSE and streaming tests."""
    async with AsyncClient(
        transport=ASGITransport(app=app), base_url="http://test"
    ) as client:
        yield client
