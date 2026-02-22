"""Step 3 — RAGRetrievalStep.

Responsibilities:
- Execute pgvector cosine similarity search on knowledge_documents
- Scope query by resolved goal_type_id from CAG context
- Fall back to unscoped search if insufficient results
- Update WorkflowRun with retrieved doc IDs
"""
from app.core.log import get_logger
from app.repositories.workflow_run_repo import WorkflowRunRepository
from app.schemas.internal import WorkflowState
from app.services.rag_service import RAGService

logger = get_logger(__name__)


class WorkflowStepError(Exception):
    """Raised when a workflow step pre-condition is not met."""


async def rag_retrieval_step(
    state: WorkflowState,
    rag_service: RAGService,
    workflow_run_repo: WorkflowRunRepository,
) -> WorkflowState:
    """Retrieve relevant knowledge chunks for prompt context injection."""

    if state.cag_context is None:
        raise WorkflowStepError("cag_context must be set before RAGRetrievalStep")

    await workflow_run_repo.advance_step(state.run_id, "rag_retrieval")

    chunks = await rag_service.retrieve(
        query_embedding=state.user_embedding,
        goal_type_id=state.cag_context.goal_type_id,
    )

    state.retrieved_chunks = chunks

    await workflow_run_repo.update_rag_result(
        run_id=state.run_id,
        doc_ids=[c.id for c in chunks],
    )

    logger.info(
        "rag_step_complete",
        run_id=str(state.run_id),
        chunks_retrieved=len(chunks),
        top_similarity=round(chunks[0].similarity, 4) if chunks else None,
    )

    return state
