"""Repository for submission records."""
import uuid

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.core import Submission
from app.repositories.base import BaseRepository


class SubmissionRepository(BaseRepository[Submission]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, Submission)

    async def create(
        self,
        user_text: str,
        goal_type: str | None,
        constraints: list[str],
        tone: str | None,
        metadata: dict,
        ip_hash: str | None = None,
    ) -> Submission:
        submission = Submission(
            id=uuid.uuid4(),
            user_text=user_text,
            goal_type=goal_type,
            constraints=constraints,
            tone=tone,
            metadata_=metadata,
            ip_hash=ip_hash,
            status="pending",
        )
        return await self.save(submission)

    async def mark_running(self, submission_id: uuid.UUID) -> None:
        await self.update_fields(submission_id, status="running")

    async def mark_completed(self, submission_id: uuid.UUID) -> None:
        await self.update_fields(submission_id, status="completed")

    async def mark_failed(self, submission_id: uuid.UUID) -> None:
        await self.update_fields(submission_id, status="failed")
