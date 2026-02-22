"""Learning Path Generator — Agno Workflow orchestrator.

Agno's Workflow class is used as the structural base:
- session_state carries all injected services and repositories
- The steps callable implements our 6-step pipeline as an async generator
- workflow.arun() is called by the FastAPI endpoint and drives SSE streaming

Step sequence:
    1. IntakeValidationStep     → validate + embed + persist DB records
    2. CAGSemanticMatchStep     → pgvector match → goal_type + tone + constraints
         └─ low confidence     → fallback template routing
    3. RAGRetrievalStep         → pgvector cosine search on knowledge_documents
         └─ few results        → unscoped fallback query
    4. PromptConstructionStep   → load DB template + resolve {variables}
         └─ routing rule match → override template selection
    5. LLMGenerationStep        → OpenAI streaming call
    6. PostProcessingStep       → SSE token emission + DB finalization
"""
import time
from collections.abc import AsyncGenerator, AsyncIterator
from typing import Any

from agno.workflow import Workflow

from app.core.log import get_logger
from app.repositories.submission_repo import SubmissionRepository
from app.repositories.workflow_run_repo import WorkflowRunRepository
from app.schemas.internal import WorkflowState
from app.schemas.request import GenerateRequest
from app.schemas.response import SSEErrorEvent, SSEProgressEvent
from app.services.cag_service import CAGService
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.prompt_service import PromptService
from app.services.rag_service import RAGService
from app.services.routing_service import RoutingService
from app.workflows.steps.cag_semantic_match import cag_semantic_match_step
from app.workflows.steps.intake_validation import intake_validation_step
from app.workflows.steps.llm_generation import llm_generation_step
from app.workflows.steps.post_processing import post_processing_step
from app.workflows.steps.prompt_construction import prompt_construction_step
from app.workflows.steps.rag_retrieval import rag_retrieval_step

logger = get_logger(__name__)


# ─── Services container ───────────────────────────────────────────────────────

class WorkflowServices:
    """Holds all injected services and repositories for a single request."""

    __slots__ = (
        "embedding_service",
        "cag_service",
        "rag_service",
        "prompt_service",
        "llm_service",
        "routing_service",
        "submission_repo",
        "workflow_run_repo",
        "ip_hash",
    )

    def __init__(
        self,
        embedding_service: EmbeddingService,
        cag_service: CAGService,
        rag_service: RAGService,
        prompt_service: PromptService,
        llm_service: LLMService,
        routing_service: RoutingService,
        submission_repo: SubmissionRepository,
        workflow_run_repo: WorkflowRunRepository,
        ip_hash: str | None = None,
    ) -> None:
        self.embedding_service = embedding_service
        self.cag_service = cag_service
        self.rag_service = rag_service
        self.prompt_service = prompt_service
        self.llm_service = llm_service
        self.routing_service = routing_service
        self.submission_repo = submission_repo
        self.workflow_run_repo = workflow_run_repo
        self.ip_hash = ip_hash


# ─── Agno steps callable ──────────────────────────────────────────────────────

async def _learning_path_pipeline(
    workflow: "Workflow",
    execution_input: Any,
) -> AsyncIterator[str]:
    """Agno steps callable — implements the 6-step learning path pipeline.

    This function is registered as workflow.steps and is invoked by
    Agno's internal run machinery. It yields raw SSE-formatted strings
    that Agno passes through to callers.
    """
    # Recover services + request from session_state
    session: dict[str, Any] = workflow.session_state or {}
    svc: WorkflowServices = session["services"]
    request: GenerateRequest = session["request"]

    start_ms = int(time.monotonic() * 1000)
    run_id_str = "pending"

    async def _run() -> AsyncGenerator[str, None]:
        nonlocal run_id_str

        state: WorkflowState | None = None

        try:
            # ── Step 1: Intake Validation ─────────────────────────────────────
            progress = SSEProgressEvent(
                step="intake_validation",
                message="Validating input and embedding query...",
                run_id=run_id_str,
            )
            yield f"data: {progress.model_dump_json()}\n\n"

            state = await intake_validation_step(
                request=request,
                embedding_service=svc.embedding_service,
                submission_repo=svc.submission_repo,
                workflow_run_repo=svc.workflow_run_repo,
                ip_hash=svc.ip_hash,
            )
            run_id_str = str(state.run_id)

            # ── Step 2: CAG Semantic Match ────────────────────────────────────
            progress = SSEProgressEvent(
                step="cag_semantic_match",
                message="Matching your intent against knowledge base...",
                run_id=run_id_str,
            )
            yield f"data: {progress.model_dump_json()}\n\n"

            state = await cag_semantic_match_step(
                state=state,
                cag_service=svc.cag_service,
                workflow_run_repo=svc.workflow_run_repo,
            )

            cag_msg = (
                f"Resolved goal: {state.cag_context.goal_type_label} "  # type: ignore[union-attr]
                f"(confidence: {state.cag_context.confidence:.0%})"  # type: ignore[union-attr]
            )
            if state.cag_context.use_fallback:  # type: ignore[union-attr]
                cag_msg += " — using fallback mode"

            yield f"data: {SSEProgressEvent(step='cag_done', message=cag_msg, run_id=run_id_str).model_dump_json()}\n\n"

            # ── Step 3: RAG Retrieval ─────────────────────────────────────────
            progress = SSEProgressEvent(
                step="rag_retrieval",
                message="Retrieving relevant learning resources...",
                run_id=run_id_str,
            )
            yield f"data: {progress.model_dump_json()}\n\n"

            state = await rag_retrieval_step(
                state=state,
                rag_service=svc.rag_service,
                workflow_run_repo=svc.workflow_run_repo,
            )

            yield f"data: {SSEProgressEvent(step='rag_done', message=f'Retrieved {len(state.retrieved_chunks)} resources', run_id=run_id_str).model_dump_json()}\n\n"

            # ── Step 4: Prompt Construction ───────────────────────────────────
            progress = SSEProgressEvent(
                step="prompt_construction",
                message="Building personalized prompt from templates...",
                run_id=run_id_str,
            )
            yield f"data: {progress.model_dump_json()}\n\n"

            state = await prompt_construction_step(
                state=state,
                prompt_service=svc.prompt_service,
                routing_service=svc.routing_service,
                workflow_run_repo=svc.workflow_run_repo,
            )

            # ── Step 5: LLM Generation ────────────────────────────────────────
            progress = SSEProgressEvent(
                step="llm_generation",
                message="Generating your personalized learning path...",
                run_id=run_id_str,
            )
            yield f"data: {progress.model_dump_json()}\n\n"

            state, token_counter = await llm_generation_step(
                state=state,
                llm_service=svc.llm_service,
                workflow_run_repo=svc.workflow_run_repo,
            )

            # ── Step 6: Post Processing + SSE Token Stream ────────────────────
            token_stream = await post_processing_step(
                state=state,
                token_counter=token_counter,
                workflow_run_repo=svc.workflow_run_repo,
                submission_repo=svc.submission_repo,
                start_time_ms=start_ms,
            )

            async for sse_chunk in token_stream:
                yield sse_chunk

        except Exception as exc:
            logger.error(
                "workflow_pipeline_error",
                run_id=run_id_str,
                error=str(exc),
                exc_info=True,
            )
            error_event = SSEErrorEvent(
                code="WORKFLOW_ERROR",
                message=str(exc),
                run_id=run_id_str if run_id_str != "pending" else None,
            )
            yield f"data: {error_event.model_dump_json()}\n\n"

            # Mark run failed if we got past intake
            if state is not None:
                try:
                    await svc.workflow_run_repo.fail(state.run_id, str(exc))
                    await svc.submission_repo.mark_failed(state.submission_id)
                except Exception:
                    pass

    return _run()


# ─── Public factory ───────────────────────────────────────────────────────────

def create_learning_path_workflow(services: WorkflowServices) -> Workflow:
    """Factory: creates a configured Agno Workflow for one HTTP request.

    Services are injected via session_state dict — Agno's native mechanism
    for passing context into the steps callable.
    """
    return Workflow(
        name="learning-path-generator",
        description="AI-powered personalized learning path generator",
        session_state={
            "services": services,
            "request": services.__dict__.get("_request"),  # set by caller
        },
        steps=_learning_path_pipeline,
        stream=True,
        telemetry=False,  # disable Agno telemetry for this demo
    )


async def run_workflow(
    request: GenerateRequest,
    services: WorkflowServices,
) -> AsyncGenerator[str, None]:
    """Entry point called by the FastAPI endpoint.

    Returns an async generator of SSE-formatted strings.
    This generator is passed directly to FastAPI's StreamingResponse.
    """
    workflow = Workflow(
        name="learning-path-generator",
        description="AI-powered personalized learning path generator",
        session_state={
            "services": services,
            "request": request,
        },
        steps=_learning_path_pipeline,
        stream=True,
        telemetry=False,
    )

    # Call Agno's arun() — it invokes our _learning_path_pipeline steps function
    # and yields events. We extract the content (SSE strings) from each event.
    try:
        async for agno_event in workflow.arun(  # type: ignore[attr-defined]
            input=request.model_dump_json(),
            stream=True,
        ):
            # Agno wraps our yielded strings in its event objects.
            # Extract the content string (which is already SSE-formatted).
            if hasattr(agno_event, "content") and agno_event.content:
                yield agno_event.content
    except AttributeError:
        # Fallback: if arun() is not available or behaves differently,
        # call the pipeline function directly.
        logger.warning("agno_arun_fallback", reason="arun not available, calling pipeline directly")
        async for sse_line in await _learning_path_pipeline(
            workflow, request.model_dump_json()
        ):
            yield sse_line
