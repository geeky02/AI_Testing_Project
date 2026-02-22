"""Reference data endpoints — read-only access to configured taxonomies."""
import uuid

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import verify_api_key
from app.db.session import get_db_session
from app.repositories.constraint_repo import ContentConstraintRepository
from app.repositories.goal_type_repo import GoalTypeRepository
from app.repositories.tone_profile_repo import ToneProfileRepository
from app.repositories.workflow_run_repo import WorkflowRunRepository
from app.schemas.response import (
    ContentConstraintResponse,
    GoalTypeResponse,
    HealthResponse,
    ToneProfileResponse,
    WorkflowRunResponse,
)

router = APIRouter()


@router.get("/health", response_model=HealthResponse, include_in_schema=True)
async def health_check(
    session: AsyncSession = Depends(get_db_session),
) -> HealthResponse:
    """Liveness probe with database connectivity check."""
    from app.core.config import settings

    db_ok = False
    try:
        from sqlalchemy import text
        await session.execute(text("SELECT 1"))
        db_ok = True
    except Exception:
        pass

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        db_connected=db_ok,
        version=settings.APP_VERSION,
    )


@router.get(
    "/goal-types",
    response_model=list[GoalTypeResponse],
    summary="List active goal types",
)
async def list_goal_types(
    session: AsyncSession = Depends(get_db_session),
    _: str = Depends(verify_api_key),
) -> list[GoalTypeResponse]:
    repo = GoalTypeRepository(session)
    rows = await repo.list_active()
    return [GoalTypeResponse.model_validate(r) for r in rows]


@router.get(
    "/tone-profiles",
    response_model=list[ToneProfileResponse],
    summary="List active tone profiles",
)
async def list_tone_profiles(
    session: AsyncSession = Depends(get_db_session),
    _: str = Depends(verify_api_key),
) -> list[ToneProfileResponse]:
    repo = ToneProfileRepository(session)
    rows = await repo.list_active()
    return [ToneProfileResponse.model_validate(r) for r in rows]


@router.get(
    "/constraints",
    response_model=list[ContentConstraintResponse],
    summary="List active content constraints",
)
async def list_constraints(
    session: AsyncSession = Depends(get_db_session),
    _: str = Depends(verify_api_key),
) -> list[ContentConstraintResponse]:
    repo = ContentConstraintRepository(session)
    rows = await repo.list_active()
    return [ContentConstraintResponse.model_validate(r) for r in rows]


@router.get(
    "/runs/{run_id}",
    response_model=WorkflowRunResponse,
    summary="Get a workflow run record by ID",
)
async def get_run(
    run_id: uuid.UUID,
    session: AsyncSession = Depends(get_db_session),
    _: str = Depends(verify_api_key),
) -> WorkflowRunResponse:
    repo = WorkflowRunRepository(session)
    run = await repo.get_by_id(run_id)
    if run is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail={"code": "NOT_FOUND", "message": f"Run {run_id} not found"},
        )
    return WorkflowRunResponse.model_validate(run)
