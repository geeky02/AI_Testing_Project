"""Step 2 — CAGSemanticMatchStep.

Responsibilities:
- Check semantic cache for near-identical prior queries
- Semantically match user_text → goal_type, tone, constraints via pgvector
- Calculate confidence; set use_fallback if below threshold
- Store match result in semantic_cache
- Update WorkflowRun with resolved context
"""
from app.core.log import get_logger
from app.repositories.workflow_run_repo import WorkflowRunRepository
from app.schemas.internal import WorkflowState
from app.services.cag_service import CAGService

logger = get_logger(__name__)


async def cag_semantic_match_step(
    state: WorkflowState,
    cag_service: CAGService,
    workflow_run_repo: WorkflowRunRepository,
) -> WorkflowState:
    """Resolve user_text to structured context via CAG semantic matching."""

    await workflow_run_repo.advance_step(state.run_id, "cag_semantic_match")

    cag_context = await cag_service.match(
        user_text=state.user_text,
        user_embedding=state.user_embedding,
        explicit_goal_type=state.requested_goal_type,
        explicit_tone=state.requested_tone,
        explicit_constraints=state.requested_constraints or None,
    )

    state.cag_context = cag_context

    # Persist diagnostics
    await workflow_run_repo.update_cag_result(
        run_id=state.run_id,
        goal_type_id=cag_context.goal_type_id,
        tone_id=cag_context.tone_id,
        constraint_ids=cag_context.constraint_ids,
        confidence=cag_context.confidence,
    )

    logger.info(
        "cag_step_complete",
        run_id=str(state.run_id),
        goal_type=cag_context.goal_type_code,
        tone=cag_context.tone_code,
        constraints=cag_context.constraint_codes,
        confidence=round(cag_context.confidence, 4),
        use_fallback=cag_context.use_fallback,
        from_cache=cag_context.from_cache,
    )

    return state
