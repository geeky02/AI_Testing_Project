"""Tests for embedding service behavior (mocked — no live OpenAI calls)."""
import pytest
from unittest.mock import AsyncMock, MagicMock

from app.core.errors import EmbeddingError
from app.services.embedding_service import EmbeddingService


class TestEmbeddingServiceUnit:
    @pytest.mark.asyncio
    async def test_embed_text_returns_1536_dims(self, mock_embedding_service):
        embedding = await mock_embedding_service.embed_text("I want to learn Python")
        assert len(embedding) == 1536

    @pytest.mark.asyncio
    async def test_embed_batch_returns_list_of_embeddings(self, mock_embedding_service):
        texts = ["text one", "text two"]
        embeddings = await mock_embedding_service.embed_batch(texts)
        assert len(embeddings) == 2
        assert all(len(e) == 1536 for e in embeddings)

    @pytest.mark.asyncio
    async def test_embed_text_strips_whitespace(self):
        """Verify text is stripped before being sent to API."""
        client = MagicMock()
        mock_response = MagicMock()
        mock_response.data = [MagicMock(embedding=[0.1] * 1536)]
        client.embeddings.create = AsyncMock(return_value=mock_response)

        service = EmbeddingService(client=client)
        await service.embed_text("  text with whitespace  ")

        call_kwargs = client.embeddings.create.call_args.kwargs
        assert call_kwargs["input"] == "text with whitespace"

    @pytest.mark.asyncio
    async def test_embed_batch_empty_returns_empty(self):
        client = MagicMock()
        service = EmbeddingService(client=client)
        result = await service.embed_batch([])
        assert result == []
        client.embeddings.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_embed_text_raises_embedding_error_on_api_failure(self):
        client = MagicMock()
        client.embeddings.create = AsyncMock(side_effect=Exception("API error"))

        service = EmbeddingService(client=client)

        with pytest.raises(EmbeddingError) as exc_info:
            await service.embed_text("some text")
        assert "API error" in str(exc_info.value)


class TestEmbeddingDimensions:
    def test_test_embedding_has_correct_dims(self, mock_embedding_service):
        """Pre-computed test embeddings must be 1536-dimensional."""
        from tests.conftest import TEST_EMBEDDING_A, TEST_EMBEDDING_B
        assert len(TEST_EMBEDDING_A) == 1536
        assert len(TEST_EMBEDDING_B) == 1536

    def test_test_embeddings_are_normalized(self):
        """Test embeddings should be approximately unit-length."""
        from tests.conftest import TEST_EMBEDDING_A
        norm = sum(x**2 for x in TEST_EMBEDDING_A) ** 0.5
        assert abs(norm - 1.0) < 1e-6

    def test_test_embeddings_are_different(self):
        """Two different seeds should produce different embeddings."""
        from tests.conftest import TEST_EMBEDDING_A, TEST_EMBEDDING_B
        # Cosine similarity < 1.0 → they are different
        dot = sum(a * b for a, b in zip(TEST_EMBEDDING_A, TEST_EMBEDDING_B))
        assert dot < 0.9999


class TestSemanticSimilarity:
    def test_identical_texts_have_high_similarity(self):
        """Same embedding should have cosine similarity = 1.0."""
        from tests.conftest import TEST_EMBEDDING_A
        dot = sum(a * b for a, b in zip(TEST_EMBEDDING_A, TEST_EMBEDDING_A))
        assert dot == pytest.approx(1.0, abs=1e-6)

    def test_different_embeddings_have_lower_similarity(self):
        from tests.conftest import TEST_EMBEDDING_A, TEST_EMBEDDING_B
        dot = sum(a * b for a, b in zip(TEST_EMBEDDING_A, TEST_EMBEDDING_B))
        assert dot < 1.0
