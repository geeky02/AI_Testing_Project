"""Repository for workflow_run audit records."""
import uuid
from datetime import datetime, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.core import WorkflowRun
from app.repositories.base import BaseRepository


class WorkflowRunRepository(BaseRepository[WorkflowRun]):
    def __init__(self, session: AsyncSession) -> None:
        super().__init__(session, WorkflowRun)

    async def create(self, submission_id: uuid.UUID) -> WorkflowRun:
        run = WorkflowRun(
            id=uuid.uuid4(),
            submission_id=submission_id,
            status="running",
            steps_completed=[],
            cag_matched_constraints=[],
            rag_retrieved_doc_ids=[],
        )
        return await self.save(run)

    async def advance_step(self, run_id: uuid.UUID, step_name: str) -> None:
        run = await self.get_by_id(run_id)
        if run is None:
            return
        completed = list(run.steps_completed or [])
        if completed and completed[-1] != step_name:
            completed.append(step_name)
        elif not completed:
            completed.append(step_name)
        run.current_step = step_name
        run.steps_completed = completed
        await self._session.flush()

    async def update_cag_result(
        self,
        run_id: uuid.UUID,
        *,
        goal_type_id: uuid.UUID,
        tone_id: uuid.UUID,
        constraint_ids: list[uuid.UUID],
        confidence: float,
    ) -> None:
        await self.update_fields(
            run_id,
            resolved_goal_type_id=goal_type_id,
            resolved_tone_id=tone_id,
            cag_confidence=confidence,
            cag_matched_constraints=[str(cid) for cid in constraint_ids],
        )

    async def update_rag_result(
        self,
        run_id: uuid.UUID,
        doc_ids: list[uuid.UUID],
    ) -> None:
        await self.update_fields(
            run_id,
            rag_retrieved_doc_ids=[str(did) for did in doc_ids],
        )

    async def update_template(self, run_id: uuid.UUID, template_id: uuid.UUID) -> None:
        await self.update_fields(run_id, resolved_template_id=template_id)

    async def complete(
        self,
        run_id: uuid.UUID,
        *,
        llm_response: str,
        tokens_used: int,
        latency_ms: int,
        final_prompt_hash: str,
    ) -> None:
        await self.update_fields(
            run_id,
            status="completed",
            llm_response=llm_response,
            tokens_used=tokens_used,
            latency_ms=latency_ms,
            final_prompt_hash=final_prompt_hash,
            completed_at=datetime.now(timezone.utc),
        )

    async def fail(self, run_id: uuid.UUID, error_message: str) -> None:
        await self.update_fields(
            run_id,
            status="failed",
            error_message=error_message,
            completed_at=datetime.now(timezone.utc),
        )

    async def get_by_submission(self, submission_id: uuid.UUID) -> list[WorkflowRun]:
        stmt = select(WorkflowRun).where(WorkflowRun.submission_id == submission_id)
        result = await self._session.execute(stmt)
        return list(result.scalars().all())
