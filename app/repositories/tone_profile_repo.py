"""Repository for tone_profiles with vector similarity search."""
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.reference import ToneProfile
from app.repositories.base import BaseRepository


class ToneProfileRepository(BaseRepository[ToneProfile]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, ToneProfile)

    async def find_similar(
        self,
        query_embedding: list[float],
        top_k: int = 1,
    ) -> list[tuple[ToneProfile, float]]:
        """Return the top-k tone profiles ordered by cosine similarity."""
        stmt = (
            select(
                ToneProfile,
                (1 - ToneProfile.embedding.cosine_distance(query_embedding)).label("similarity"),
            )
            .where(ToneProfile.is_active.is_(True))
            .where(ToneProfile.embedding.is_not(None))
            .order_by(ToneProfile.embedding.cosine_distance(query_embedding))
            .limit(top_k)
        )
        result = await self._session.execute(stmt)
        rows = result.all()
        return [(row[0], float(row[1])) for row in rows]
