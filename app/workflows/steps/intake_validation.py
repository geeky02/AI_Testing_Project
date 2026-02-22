"""Step 1 — IntakeValidationStep.

Responsibilities:
- Sanitize and validate incoming request
- Persist Submission + WorkflowRun DB records
- Embed user_text via OpenAI → store on WorkflowState
"""
import uuid

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import ValidationError
from app.core.log import get_logger
from app.repositories.submission_repo import SubmissionRepository
from app.repositories.workflow_run_repo import WorkflowRunRepository
from app.schemas.internal import WorkflowState
from app.schemas.request import GenerateRequest
from app.services.embedding_service import EmbeddingService

logger = get_logger(__name__)

_MIN_TEXT_LEN = 10
_MAX_TEXT_LEN = 2000


async def intake_validation_step(
    request: GenerateRequest,
    embedding_service: EmbeddingService,
    submission_repo: SubmissionRepository,
    workflow_run_repo: WorkflowRunRepository,
    ip_hash: str | None = None,
) -> WorkflowState:
    """Validate, persist, and embed. Returns an initialized WorkflowState."""

    # ── 1. Length guard (secondary to Pydantic) ───────────────────────────────
    text = request.user_text.strip()
    if len(text) < _MIN_TEXT_LEN:
        raise ValidationError(f"user_text too short (min {_MIN_TEXT_LEN} chars)")
    if len(text) > _MAX_TEXT_LEN:
        raise ValidationError(f"user_text too long (max {_MAX_TEXT_LEN} chars)")

    # ── 2. Persist submission ─────────────────────────────────────────────────
    submission = await submission_repo.create(
        user_text=text,
        goal_type=request.goal_type,
        constraints=request.constraints,
        tone=request.tone,
        metadata=request.metadata,
        ip_hash=ip_hash,
    )
    await submission_repo.mark_running(submission.id)

    # ── 3. Persist workflow run ───────────────────────────────────────────────
    run = await workflow_run_repo.create(submission_id=submission.id)
    await workflow_run_repo.advance_step(run.id, "intake_validation")

    logger.info(
        "intake_step_complete",
        submission_id=str(submission.id),
        run_id=str(run.id),
    )

    # ── 4. Embed user_text ────────────────────────────────────────────────────
    user_embedding = await embedding_service.embed_text(text)

    logger.info(
        "user_text_embedded",
        run_id=str(run.id),
        dims=len(user_embedding),
    )

    return WorkflowState(
        submission_id=submission.id,
        run_id=run.id,
        user_text=text,
        requested_goal_type=request.goal_type,
        requested_constraints=list(request.constraints),
        requested_tone=request.tone,
        request_metadata=dict(request.metadata),
        user_embedding=user_embedding,
    )
