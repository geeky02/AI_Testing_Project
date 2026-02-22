"""Step 6 — PostProcessingStep.

Responsibilities:
- Consume the LLM token stream from Step 5
- Yield typed SSE events to the FastAPI streaming response
- Accumulate the full response string
- Finalize the WorkflowRun DB record
- On error: yield an SSE error event and mark run as failed
"""
import hashlib
import time
from collections.abc import AsyncGenerator

from app.core.errors import AppError
from app.core.log import get_logger
from app.repositories.submission_repo import SubmissionRepository
from app.repositories.workflow_run_repo import WorkflowRunRepository
from app.schemas.internal import WorkflowState
from app.schemas.response import (
    RunSummary,
    SSEDoneEvent,
    SSEErrorEvent,
    SSETokenEvent,
)
from app.services.llm_service import TokenCounter

logger = get_logger(__name__)


async def post_processing_step(
    state: WorkflowState,
    token_counter: TokenCounter,
    workflow_run_repo: WorkflowRunRepository,
    submission_repo: SubmissionRepository,
    start_time_ms: int,
) -> AsyncGenerator[str, None]:
    """Yield SSE-formatted strings and finalize DB records."""

    async def _stream() -> AsyncGenerator[str, None]:
        full_response: list[str] = []
        run_id_str = str(state.run_id)

        await workflow_run_repo.advance_step(state.run_id, "post_processing")

        try:
            # ── Stream tokens ─────────────────────────────────────────────────
            if state.llm_stream is None:
                raise AppError("LLM stream not initialized")

            async for token in state.llm_stream:
                full_response.append(token)
                event = SSETokenEvent(content=token, run_id=run_id_str)
                yield f"data: {event.model_dump_json()}\n\n"

            # ── Build final summary ───────────────────────────────────────────
            state.final_response = "".join(full_response)
            state.tokens_used = token_counter.tokens_used
            state.latency_ms = int(time.monotonic() * 1000) - start_time_ms

            summary = RunSummary(
                goal_type=state.cag_context.goal_type_code if state.cag_context else None,
                tone=state.cag_context.tone_code if state.cag_context else None,
                constraints_applied=(
                    state.cag_context.constraint_codes if state.cag_context else []
                ),
                rag_chunks_used=len(state.retrieved_chunks),
                cag_confidence=state.cag_context.confidence if state.cag_context else None,
                cag_from_cache=state.cag_context.from_cache if state.cag_context else False,
                tokens_used=state.tokens_used,
                latency_ms=state.latency_ms,
                template_code=(
                    state.assembled_prompt.template_code if state.assembled_prompt else None
                ),
            )

            done_event = SSEDoneEvent(run_id=run_id_str, summary=summary)
            yield f"data: {done_event.model_dump_json()}\n\n"

            # ── Finalize DB records ───────────────────────────────────────────
            prompt_hash = (
                hashlib.sha256(
                    (
                        state.assembled_prompt.system_prompt
                        + state.assembled_prompt.user_prompt
                    ).encode()
                ).hexdigest()
                if state.assembled_prompt
                else ""
            )

            await workflow_run_repo.complete(
                run_id=state.run_id,
                llm_response=state.final_response,
                tokens_used=state.tokens_used,
                latency_ms=state.latency_ms,
                final_prompt_hash=prompt_hash,
            )
            await submission_repo.mark_completed(state.submission_id)

            logger.info(
                "post_processing_complete",
                run_id=run_id_str,
                tokens_used=state.tokens_used,
                latency_ms=state.latency_ms,
            )

        except AppError as exc:
            logger.error("workflow_app_error", run_id=run_id_str, error=exc.message)
            error_event = SSEErrorEvent(
                code=exc.code,
                message=exc.message,
                run_id=run_id_str,
            )
            yield f"data: {error_event.model_dump_json()}\n\n"
            await workflow_run_repo.fail(state.run_id, exc.message)
            await submission_repo.mark_failed(state.submission_id)

        except Exception as exc:
            logger.error("workflow_unexpected_error", run_id=run_id_str, error=str(exc))
            error_event = SSEErrorEvent(
                code="WORKFLOW_ERROR",
                message=str(exc),
                run_id=run_id_str,
            )
            yield f"data: {error_event.model_dump_json()}\n\n"
            await workflow_run_repo.fail(state.run_id, str(exc))
            await submission_repo.mark_failed(state.submission_id)

    return _stream()
