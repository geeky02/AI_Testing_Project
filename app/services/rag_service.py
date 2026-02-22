"""RAG (Retrieval-Augmented Generation) service.

Retrieves the top-k most semantically relevant knowledge document chunks
for the user's query using pgvector cosine similarity.
"""
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import RAGRetrievalError
from app.core.log import get_logger
from app.repositories.knowledge_doc_repo import KnowledgeDocumentRepository
from app.schemas.internal import DocumentChunk

logger = get_logger(__name__)


class RAGService:
    """Retrieves relevant knowledge chunks for prompt context injection.

    Flow:
    1. Query knowledge_documents with cosine similarity (scoped by goal_type_id)
    2. If result count < RAG_MIN_CHUNKS: re-query without scope (broader fallback)
    3. Return ranked, deduplicated list of DocumentChunk objects
    """

    def __init__(self, session: AsyncSession) -> None:
        self._repo = KnowledgeDocumentRepository(session)

    async def retrieve(
        self,
        query_embedding: list[float],
        goal_type_id: uuid.UUID | None,
    ) -> list[DocumentChunk]:
        """Return top-k chunks ordered by relevance."""
        try:
            chunks = await self._repo.find_similar(
                query_embedding=query_embedding,
                goal_type_id=goal_type_id,
                top_k=settings.RAG_TOP_K,
                min_similarity=settings.RAG_SIMILARITY_THRESHOLD,
            )

            logger.info(
                "rag_scoped_retrieval",
                goal_type_id=str(goal_type_id),
                chunks_found=len(chunks),
            )

            # ── Fallback: re-query without goal_type scope ────────────────────
            if len(chunks) < settings.RAG_MIN_CHUNKS and goal_type_id is not None:
                logger.warning(
                    "rag_fallback_to_unscoped",
                    found=len(chunks),
                    min_required=settings.RAG_MIN_CHUNKS,
                )
                chunks = await self._repo.find_similar(
                    query_embedding=query_embedding,
                    goal_type_id=None,  # unscoped
                    top_k=settings.RAG_TOP_K,
                    min_similarity=settings.RAG_SIMILARITY_THRESHOLD,
                )
                logger.info("rag_unscoped_retrieval", chunks_found=len(chunks))

            return chunks

        except Exception as exc:
            logger.error("rag_retrieval_failed", error=str(exc))
            raise RAGRetrievalError(f"RAG retrieval failed: {exc}") from exc
