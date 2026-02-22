"""OpenAI embedding service with retry logic."""
from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from app.core.config import settings
from app.core.errors import EmbeddingError
from app.core.log import get_logger

logger = get_logger(__name__)


class EmbeddingService:
    """Wraps the OpenAI embeddings API with batching and retry."""

    def __init__(self, client: AsyncOpenAI | None = None) -> None:
        self._client = client or AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
        self._model = settings.OPENAI_EMBEDDING_MODEL
        self._dimensions = settings.OPENAI_EMBEDDING_DIMENSIONS

    @retry(
        stop=stop_after_attempt(3),
        wait=wait_exponential(multiplier=1, min=1, max=8),
        reraise=True,
    )
    async def embed_text(self, text: str) -> list[float]:
        """Embed a single string. Raises EmbeddingError on failure."""
        try:
            response = await self._client.embeddings.create(
                input=text.strip(),
                model=self._model,
                dimensions=self._dimensions,
            )
            return response.data[0].embedding
        except Exception as exc:
            logger.error("embedding_failed", text_preview=text[:80], error=str(exc))
            raise EmbeddingError(f"Failed to embed text: {exc}") from exc

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of texts in one API call (max 2048 inputs)."""
        if not texts:
            return []
        try:
            response = await self._client.embeddings.create(
                input=[t.strip() for t in texts],
                model=self._model,
                dimensions=self._dimensions,
            )
            # Sort by index to maintain input order
            sorted_data = sorted(response.data, key=lambda d: d.index)
            return [d.embedding for d in sorted_data]
        except Exception as exc:
            logger.error("batch_embedding_failed", count=len(texts), error=str(exc))
            raise EmbeddingError(f"Batch embedding failed: {exc}") from exc
