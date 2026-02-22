"""Generic async repository base class."""
from typing import Any, Generic, TypeVar
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.base import Base

ModelT = TypeVar("ModelT", bound=Base)


class BaseRepository(Generic[ModelT]):
    """Thin async CRUD layer over SQLAlchemy ORM."""

    def __init__(self, session: AsyncSession, model: type[ModelT]) -> None:
        self._session = session
        self._model = model

    async def get_by_id(self, entity_id: UUID) -> ModelT | None:
        result = await self._session.execute(
            select(self._model).where(self._model.id == entity_id)  # type: ignore[attr-defined]
        )
        return result.scalar_one_or_none()

    async def get_by_code(self, code: str) -> ModelT | None:
        result = await self._session.execute(
            select(self._model).where(self._model.code == code)  # type: ignore[attr-defined]
        )
        return result.scalar_one_or_none()

    async def list_active(self) -> list[ModelT]:
        result = await self._session.execute(
            select(self._model).where(self._model.is_active.is_(True))  # type: ignore[attr-defined]
        )
        return list(result.scalars().all())

    async def save(self, instance: ModelT) -> ModelT:
        self._session.add(instance)
        await self._session.flush()
        await self._session.refresh(instance)
        return instance

    async def update_fields(self, entity_id: UUID, **kwargs: Any) -> ModelT | None:
        instance = await self.get_by_id(entity_id)
        if instance is None:
            return None
        for key, value in kwargs.items():
            setattr(instance, key, value)
        await self._session.flush()
        return instance
