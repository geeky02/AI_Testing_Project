"""Step 4 — PromptConstructionStep.

Responsibilities:
- Evaluate DB routing_rules for template override
- Load the appropriate PromptTemplate from the DB
- Resolve all {variable} slots from the workflow context
- Validate that all required_vars are filled
- Store resolved template reference on WorkflowRun
"""
import hashlib

from app.core.errors import PromptConstructionError
from app.core.log import get_logger
from app.repositories.workflow_run_repo import WorkflowRunRepository
from app.schemas.internal import WorkflowState
from app.services.prompt_service import PromptService
from app.services.routing_service import RoutingService

logger = get_logger(__name__)


async def prompt_construction_step(
    state: WorkflowState,
    prompt_service: PromptService,
    routing_service: RoutingService,
    workflow_run_repo: WorkflowRunRepository,
) -> WorkflowState:
    """Assemble the final, fully-resolved prompt from DB template + context."""

    if state.cag_context is None:
        raise PromptConstructionError("cag_context required for prompt construction")

    await workflow_run_repo.advance_step(state.run_id, "prompt_construction")

    # ── Evaluate routing rules ────────────────────────────────────────────────
    routing_action = await routing_service.evaluate(state.cag_context)

    if routing_action:
        logger.info(
            "routing_action_applied",
            run_id=str(state.run_id),
            action=routing_action,
        )

    # ── Build assembled prompt ────────────────────────────────────────────────
    assembled = await prompt_service.build(
        cag_context=state.cag_context,
        retrieved_chunks=state.retrieved_chunks,
        user_text=state.user_text,
        routing_action=routing_action,
    )

    state.assembled_prompt = assembled

    # Store a hash (not the full prompt) for audit / dedup
    prompt_hash = hashlib.sha256(
        (assembled.system_prompt + assembled.user_prompt).encode()
    ).hexdigest()

    await workflow_run_repo.update_template(
        run_id=state.run_id,
        template_id=assembled.template_id,
    )

    logger.info(
        "prompt_construction_complete",
        run_id=str(state.run_id),
        template_code=assembled.template_code,
        template_version=assembled.template_version,
        prompt_hash=prompt_hash[:12],
    )

    return state
