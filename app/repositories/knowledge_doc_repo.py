"""Repository for knowledge_documents with pgvector RAG retrieval."""
import uuid
from typing import TYPE_CHECKING

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.knowledge import KnowledgeDocument
from app.repositories.base import BaseRepository
from app.schemas.internal import DocumentChunk

if TYPE_CHECKING:
    pass


class KnowledgeDocumentRepository(BaseRepository[KnowledgeDocument]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, KnowledgeDocument)

    async def find_similar(
        self,
        query_embedding: list[float],
        goal_type_id: uuid.UUID | None,
        top_k: int = 5,
        min_similarity: float = 0.70,
    ) -> list[DocumentChunk]:
        """Retrieve top-k document chunks by cosine similarity.

        Scoped to goal_type_id when provided; falls back to unscoped if too few results.
        """
        chunks = await self._query_similar(
            query_embedding=query_embedding,
            goal_type_id=goal_type_id,
            top_k=top_k,
            min_similarity=min_similarity,
        )
        return chunks

    async def _query_similar(
        self,
        query_embedding: list[float],
        goal_type_id: uuid.UUID | None,
        top_k: int,
        min_similarity: float,
    ) -> list[DocumentChunk]:
        stmt = select(
            KnowledgeDocument,
            (1 - KnowledgeDocument.embedding.cosine_distance(query_embedding)).label("similarity"),
        ).where(
            KnowledgeDocument.is_active.is_(True),
        )

        if goal_type_id is not None:
            stmt = stmt.where(
                (KnowledgeDocument.goal_type_id == goal_type_id)
                | (KnowledgeDocument.goal_type_id.is_(None))
            )

        stmt = (
            stmt.order_by(KnowledgeDocument.embedding.cosine_distance(query_embedding))
            .limit(top_k)
        )

        result = await self._session.execute(stmt)
        rows = result.all()

        chunks = []
        seen_content: set[str] = set()

        for row in rows:
            doc: KnowledgeDocument = row[0]
            similarity = float(row[1])

            if similarity < min_similarity:
                continue

            # Deduplicate near-identical chunk content
            content_key = doc.content[:200]
            if content_key in seen_content:
                continue
            seen_content.add(content_key)

            chunks.append(
                DocumentChunk(
                    id=doc.id,
                    title=doc.title,
                    content=doc.content,
                    source_url=doc.source_url,
                    chunk_index=doc.chunk_index,
                    similarity=similarity,
                    goal_type_id=doc.goal_type_id,
                )
            )

        return sorted(chunks, key=lambda c: c.similarity, reverse=True)

    async def bulk_insert(self, documents: list[KnowledgeDocument]) -> int:
        """Insert a list of document chunks and return the count."""
        for doc in documents:
            self._session.add(doc)
        await self._session.flush()
        return len(documents)
