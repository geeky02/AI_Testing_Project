"""Step 5 — LLMGenerationStep.

Responsibilities:
- Call OpenAI chat completions API with stream=True
- Attach the async token generator to WorkflowState
- The token generator is consumed by Step 6 (PostProcessingStep)
"""
from app.core.errors import PromptConstructionError
from app.core.log import get_logger
from app.repositories.workflow_run_repo import WorkflowRunRepository
from app.schemas.internal import WorkflowState
from app.services.llm_service import LLMService, TokenCounter

logger = get_logger(__name__)


async def llm_generation_step(
    state: WorkflowState,
    llm_service: LLMService,
    workflow_run_repo: WorkflowRunRepository,
) -> tuple[WorkflowState, TokenCounter]:
    """Initiate the LLM stream; the generator is stored on state for Step 6."""

    if state.assembled_prompt is None:
        raise PromptConstructionError("assembled_prompt required for LLM generation")

    await workflow_run_repo.advance_step(state.run_id, "llm_generation")

    stream, token_counter = await llm_service.stream(state.assembled_prompt)
    state.llm_stream = stream

    logger.info(
        "llm_generation_initiated",
        run_id=str(state.run_id),
        model=state.assembled_prompt.template_code,
    )

    return state, token_counter
