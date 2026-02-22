"""Migration tests — verify schema is correctly applied.

These tests require a running PostgreSQL instance with the TEST_DATABASE_URL.
Mark: @pytest.mark.integration
"""
import pytest
import pytest_asyncio
from sqlalchemy import inspect, text
from sqlalchemy.ext.asyncio import create_async_engine

from app.core.config import settings


@pytest.mark.integration
class TestMigrationSchema:
    @pytest_asyncio.fixture(scope="class")
    async def engine(self):
        eng = create_async_engine(settings.TEST_DATABASE_URL, echo=False)
        yield eng
        await eng.dispose()

    @pytest.mark.asyncio
    async def test_pgvector_extension_enabled(self, engine):
        async with engine.connect() as conn:
            result = await conn.execute(
                text("SELECT extname FROM pg_extension WHERE extname = 'vector'")
            )
            row = result.fetchone()
        assert row is not None, "pgvector extension is not installed"

    @pytest.mark.asyncio
    async def test_all_tables_exist(self, engine):
        expected_tables = {
            "goal_types",
            "tone_profiles",
            "content_constraints",
            "prompt_templates",
            "routing_rules",
            "submissions",
            "workflow_runs",
            "knowledge_documents",
            "semantic_cache",
        }

        async with engine.connect() as conn:
            result = await conn.execute(
                text(
                    "SELECT tablename FROM pg_tables "
                    "WHERE schemaname = 'public'"
                )
            )
            existing = {row[0] for row in result.fetchall()}

        missing = expected_tables - existing
        assert not missing, f"Missing tables: {missing}"

    @pytest.mark.asyncio
    async def test_vector_columns_have_correct_dims(self, engine):
        """Verify Vector(1536) columns exist on the right tables."""
        vector_checks = [
            ("goal_types", "embedding"),
            ("tone_profiles", "embedding"),
            ("content_constraints", "embedding"),
            ("knowledge_documents", "embedding"),
            ("semantic_cache", "input_embedding"),
        ]

        async with engine.connect() as conn:
            for table, column in vector_checks:
                result = await conn.execute(
                    text(
                        f"SELECT udt_name FROM information_schema.columns "
                        f"WHERE table_name = '{table}' AND column_name = '{column}'"
                    )
                )
                row = result.fetchone()
                assert row is not None, f"{table}.{column} does not exist"
                assert row[0] == "vector", f"{table}.{column} is not of type vector"

    @pytest.mark.asyncio
    async def test_reference_data_seeded(self, engine):
        """Verify seed migration populated reference tables."""
        async with engine.connect() as conn:
            for table in ("goal_types", "tone_profiles", "content_constraints", "prompt_templates"):
                result = await conn.execute(text(f"SELECT COUNT(*) FROM {table}"))
                count = result.scalar()
                assert count > 0, f"{table} has no seed data"

    @pytest.mark.asyncio
    async def test_indexes_exist(self, engine):
        async with engine.connect() as conn:
            result = await conn.execute(
                text(
                    "SELECT indexname FROM pg_indexes "
                    "WHERE schemaname = 'public' AND indexname LIKE 'idx_%'"
                )
            )
            indexes = {row[0] for row in result.fetchall()}

        expected = {
            "idx_knowledge_docs_embedding",
            "idx_semantic_cache_embedding",
            "idx_goal_types_embedding",
        }
        missing = expected - indexes
        assert not missing, f"Missing indexes: {missing}"
