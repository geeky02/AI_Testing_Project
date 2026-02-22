"""POST /api/v1/generate — SSE streaming learning path generation endpoint."""
from collections.abc import AsyncGenerator

from fastapi import APIRouter, Depends
from fastapi.responses import StreamingResponse

from app.api.deps import get_workflow_services
from app.core.security import verify_api_key
from app.schemas.request import GenerateRequest
from app.workflows.learning_path_workflow import WorkflowServices, run_workflow

router = APIRouter()


async def _event_stream(
    request: GenerateRequest,
    services: WorkflowServices,
) -> AsyncGenerator[str, None]:
    """Yield SSE-formatted strings from the workflow pipeline."""
    async for chunk in run_workflow(request=request, services=services):
        yield chunk


@router.post(
    "/generate",
    summary="Generate a personalized learning path (SSE stream)",
    description=(
        "Accepts a free-text learning goal plus structured parameters. "
        "Returns a Server-Sent Events stream of typed events: "
        "progress, token, done, and error."
    ),
    responses={
        200: {
            "description": "SSE stream of token and control events",
            "content": {
                "text/event-stream": {
                    "example": (
                        'data: {"type":"progress","step":"intake_validation",...}\n\n'
                        'data: {"type":"token","content":"Here ",...}\n\n'
                        'data: {"type":"done","summary":{...}}\n\n'
                    )
                }
            },
        },
        401: {"description": "Missing or invalid API key"},
        422: {"description": "Request validation error"},
    },
)
async def generate_learning_path(
    request: GenerateRequest,
    services: WorkflowServices = Depends(get_workflow_services),
    _: str = Depends(verify_api_key),
) -> StreamingResponse:
    """
    **POST /api/v1/generate**

    Runs the 6-step Agno workflow and streams the output via SSE:

    1. **IntakeValidationStep** — validate + embed user_text
    2. **CAGSemanticMatchStep** — resolve intent → goal_type, tone, constraints
    3. **RAGRetrievalStep** — fetch relevant knowledge chunks via pgvector
    4. **PromptConstructionStep** — load DB template + resolve {variables}
    5. **LLMGenerationStep** — stream tokens from OpenAI
    6. **PostProcessingStep** — emit SSE events + finalize DB
    """
    return StreamingResponse(
        _event_stream(request=request, services=services),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",  # disable nginx buffering
        },
    )
