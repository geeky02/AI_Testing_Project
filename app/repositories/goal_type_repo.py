"""Repository for goal_types reference table with vector similarity search."""
from sqlalchemy import select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.reference import GoalType
from app.repositories.base import BaseRepository


class GoalTypeRepository(BaseRepository[GoalType]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, GoalType)

    async def find_similar(
        self,
        query_embedding: list[float],
        top_k: int = 3,
    ) -> list[tuple[GoalType, float]]:
        """Return the top-k goal_types ordered by cosine similarity to query_embedding."""
        stmt = (
            select(
                GoalType,
                (1 - GoalType.embedding.cosine_distance(query_embedding)).label("similarity"),
            )
            .where(GoalType.is_active.is_(True))
            .where(GoalType.embedding.is_not(None))
            .order_by(GoalType.embedding.cosine_distance(query_embedding))
            .limit(top_k)
        )
        result = await self._session.execute(stmt)
        rows = result.all()
        return [(row[0], float(row[1])) for row in rows]
