"""Unit tests for RAG retrieval logic."""
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.schemas.internal import DocumentChunk
from app.services.rag_service import RAGService


def _make_chunk(similarity: float = 0.85, goal_type_id=None) -> DocumentChunk:
    return DocumentChunk(
        id=uuid.uuid4(),
        title="Test Document",
        content="Test content for RAG retrieval.",
        source_url="https://example.com",
        chunk_index=0,
        similarity=similarity,
        goal_type_id=goal_type_id or uuid.uuid4(),
    )


class TestRAGService:
    def _build_service(self, chunks_scoped, chunks_unscoped=None) -> RAGService:
        service = RAGService.__new__(RAGService)
        service._repo = MagicMock()

        call_count = {"n": 0}

        async def mock_find_similar(*args, **kwargs):
            n = call_count["n"]
            call_count["n"] += 1
            if n == 0:
                return chunks_scoped
            return chunks_unscoped or []

        service._repo.find_similar = AsyncMock(side_effect=mock_find_similar)
        return service

    @pytest.mark.asyncio
    async def test_returns_chunks_ordered_by_similarity(self):
        chunks = [_make_chunk(0.91), _make_chunk(0.85), _make_chunk(0.78)]
        service = self._build_service(chunks_scoped=chunks)

        result = await service.retrieve(
            query_embedding=[0.1] * 1536,
            goal_type_id=uuid.uuid4(),
        )

        assert len(result) == 3
        # Should be sorted descending
        similarities = [c.similarity for c in result]
        assert similarities == sorted(similarities, reverse=True)

    @pytest.mark.asyncio
    async def test_fallback_to_unscoped_when_insufficient_results(self):
        unscoped_chunks = [_make_chunk(0.82), _make_chunk(0.79)]
        service = self._build_service(
            chunks_scoped=[_make_chunk(0.91)],  # only 1 → below min_chunks (2)
            chunks_unscoped=unscoped_chunks,
        )

        # Patch settings
        import app.services.rag_service as rag_module
        original_min = rag_module.settings.RAG_MIN_CHUNKS
        rag_module.settings.RAG_MIN_CHUNKS = 2

        try:
            result = await service.retrieve(
                query_embedding=[0.1] * 1536,
                goal_type_id=uuid.uuid4(),
            )
            # Should have fallen back to unscoped
            assert service._repo.find_similar.call_count == 2
        finally:
            rag_module.settings.RAG_MIN_CHUNKS = original_min

    @pytest.mark.asyncio
    async def test_no_fallback_when_sufficient_results(self):
        chunks = [_make_chunk(0.91), _make_chunk(0.85), _make_chunk(0.78)]
        service = self._build_service(chunks_scoped=chunks)

        import app.services.rag_service as rag_module
        original_min = rag_module.settings.RAG_MIN_CHUNKS
        rag_module.settings.RAG_MIN_CHUNKS = 2

        try:
            await service.retrieve(
                query_embedding=[0.1] * 1536,
                goal_type_id=uuid.uuid4(),
            )
            # Only one DB call — no fallback
            assert service._repo.find_similar.call_count == 1
        finally:
            rag_module.settings.RAG_MIN_CHUNKS = original_min

    @pytest.mark.asyncio
    async def test_rag_error_raises_rag_retrieval_error(self):
        from app.core.errors import RAGRetrievalError

        service = RAGService.__new__(RAGService)
        service._repo = MagicMock()
        service._repo.find_similar = AsyncMock(side_effect=RuntimeError("DB connection lost"))

        with pytest.raises(RAGRetrievalError):
            await service.retrieve(query_embedding=[0.1] * 1536, goal_type_id=uuid.uuid4())
