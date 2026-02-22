"""Repository for the semantic cache (CAG cache-augmented generation cache)."""
import hashlib
import uuid
from datetime import datetime, timezone

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.core import SemanticCache
from app.repositories.base import BaseRepository
from app.schemas.internal import CAGContext


class SemanticCacheRepository(BaseRepository[SemanticCache]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, SemanticCache)

    @staticmethod
    def compute_hash(text: str) -> str:
        """SHA-256 hash of normalized (lowercased + stripped) input."""
        normalized = text.lower().strip()
        return hashlib.sha256(normalized.encode()).hexdigest()

    async def find_by_hash(self, input_hash: str) -> SemanticCache | None:
        """Exact hash lookup (O(1) via unique index)."""
        stmt = select(SemanticCache).where(SemanticCache.input_hash == input_hash)
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def find_similar(
        self,
        query_embedding: list[float],
        min_similarity: float = 0.97,
    ) -> SemanticCache | None:
        """Find a cached entry whose embedding is near-identical to the query.

        Uses cosine similarity; only returns a match if similarity ≥ min_similarity.
        """
        stmt = (
            select(
                SemanticCache,
                (1 - SemanticCache.input_embedding.cosine_distance(query_embedding)).label("similarity"),
            )
            .order_by(SemanticCache.input_embedding.cosine_distance(query_embedding))
            .limit(1)
        )
        result = await self._session.execute(stmt)
        row = result.first()

        if row is None:
            return None

        cache_entry: SemanticCache = row[0]
        similarity = float(row[1])

        if similarity < min_similarity:
            return None

        # Increment hit counter
        await self._session.execute(
            update(SemanticCache)
            .where(SemanticCache.id == cache_entry.id)
            .values(
                hit_count=SemanticCache.hit_count + 1,
                last_hit_at=datetime.now(timezone.utc),
            )
        )

        return cache_entry

    async def store(
        self,
        input_text: str,
        input_embedding: list[float],
        cag_context: CAGContext,
    ) -> SemanticCache:
        """Persist a CAG result in the semantic cache."""
        input_hash = self.compute_hash(input_text)

        entry = SemanticCache(
            input_hash=input_hash,
            input_embedding=input_embedding,
            matched_goal_type_id=cag_context.goal_type_id,
            matched_tone_id=cag_context.tone_id,
            matched_constraint_ids=[str(cid) for cid in cag_context.constraint_ids],
            confidence=cag_context.confidence,
        )
        return await self.save(entry)
