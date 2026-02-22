"""Repository for content_constraints with vector similarity search."""
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.reference import ContentConstraint
from app.repositories.base import BaseRepository


class ContentConstraintRepository(BaseRepository[ContentConstraint]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, ContentConstraint)

    async def find_similar(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        min_similarity: float = 0.65,
    ) -> list[tuple[ContentConstraint, float]]:
        """Return constraints semantically matching the query.

        Only returns matches above min_similarity to avoid false positives.
        """
        stmt = (
            select(
                ContentConstraint,
                (1 - ContentConstraint.embedding.cosine_distance(query_embedding)).label("similarity"),
            )
            .where(ContentConstraint.is_active.is_(True))
            .where(ContentConstraint.embedding.is_not(None))
            .order_by(ContentConstraint.embedding.cosine_distance(query_embedding))
            .limit(top_k)
        )
        result = await self._session.execute(stmt)
        rows = result.all()
        return [
            (row[0], float(row[1]))
            for row in rows
            if float(row[1]) >= min_similarity
        ]

    async def get_by_codes(self, codes: list[str]) -> list[ContentConstraint]:
        """Fetch constraints by a list of known codes (explicit request field)."""
        if not codes:
            return []
        stmt = select(ContentConstraint).where(
            ContentConstraint.code.in_(codes),
            ContentConstraint.is_active.is_(True),
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())
