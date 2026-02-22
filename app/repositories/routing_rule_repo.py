"""Repository for DB-driven routing rules."""
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.reference import RoutingRule
from app.repositories.base import BaseRepository


class RoutingRuleRepository(BaseRepository[RoutingRule]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, RoutingRule)

    async def get_active_rules(self) -> list[RoutingRule]:
        """Return all active rules ordered by priority (highest first)."""
        stmt = (
            select(RoutingRule)
            .where(RoutingRule.is_active.is_(True))
            .order_by(RoutingRule.priority.desc())
        )
        result = await self._session.execute(stmt)
        return list(result.scalars().all())
