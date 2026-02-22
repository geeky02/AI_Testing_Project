"""FastAPI dependency injection providers."""
from collections.abc import AsyncGenerator

from fastapi import Depends, Request
from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.db.session import get_db_session
from app.repositories.submission_repo import SubmissionRepository
from app.repositories.workflow_run_repo import WorkflowRunRepository
from app.services.cag_service import CAGService
from app.services.embedding_service import EmbeddingService
from app.services.llm_service import LLMService
from app.services.prompt_service import PromptService
from app.services.rag_service import RAGService
from app.services.routing_service import RoutingService
from app.workflows.learning_path_workflow import WorkflowServices

# Shared OpenAI client (one per process)
_openai_client: AsyncOpenAI | None = None


def get_openai_client() -> AsyncOpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    return _openai_client


async def get_embedding_service(
    client: AsyncOpenAI = Depends(get_openai_client),
) -> EmbeddingService:
    return EmbeddingService(client=client)


async def get_llm_service(
    client: AsyncOpenAI = Depends(get_openai_client),
) -> LLMService:
    return LLMService(client=client)


async def get_workflow_services(
    request: Request,
    session: AsyncSession = Depends(get_db_session),
    embedding_service: EmbeddingService = Depends(get_embedding_service),
    llm_service: LLMService = Depends(get_llm_service),
) -> WorkflowServices:
    """Construct and inject all workflow services for a single request."""
    ip_hash: str | None = None
    if request.client:
        import hashlib
        ip_hash = hashlib.sha256(request.client.host.encode()).hexdigest()[:16]

    return WorkflowServices(
        embedding_service=embedding_service,
        cag_service=CAGService(session=session, embedding_service=embedding_service),
        rag_service=RAGService(session=session),
        prompt_service=PromptService(session=session),
        llm_service=llm_service,
        routing_service=RoutingService(session=session),
        submission_repo=SubmissionRepository(session=session),
        workflow_run_repo=WorkflowRunRepository(session=session),
        ip_hash=ip_hash,
    )
