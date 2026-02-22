"""Repository for DB-driven prompt templates."""
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.reference import PromptTemplate
from app.repositories.base import BaseRepository


class PromptTemplateRepository(BaseRepository[PromptTemplate]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, PromptTemplate)

    async def get_for_goal_type(self, goal_type_id: uuid.UUID) -> PromptTemplate | None:
        """Return the active template scoped to a specific goal type."""
        stmt = (
            select(PromptTemplate)
            .where(
                PromptTemplate.goal_type_id == goal_type_id,
                PromptTemplate.is_active.is_(True),
            )
            .order_by(PromptTemplate.version.desc())
            .limit(1)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_universal(self) -> PromptTemplate | None:
        """Return the active universal template (goal_type_id IS NULL)."""
        stmt = (
            select(PromptTemplate)
            .where(
                PromptTemplate.goal_type_id.is_(None),
                PromptTemplate.is_active.is_(True),
            )
            .order_by(PromptTemplate.version.desc())
            .limit(1)
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()

    async def get_by_code(self, code: str) -> PromptTemplate | None:
        stmt = select(PromptTemplate).where(
            PromptTemplate.code == code,
            PromptTemplate.is_active.is_(True),
        )
        result = await self._session.execute(stmt)
        return result.scalar_one_or_none()
