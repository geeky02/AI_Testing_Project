"""SSE event schemas and API response models."""
import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class SSEEventType(StrEnum):
    TOKEN = "token"
    PROGRESS = "progress"
    DONE = "done"
    ERROR = "error"


class SSETokenEvent(BaseModel):
    type: SSEEventType = SSEEventType.TOKEN
    content: str
    run_id: str


class SSEProgressEvent(BaseModel):
    type: SSEEventType = SSEEventType.PROGRESS
    step: str
    message: str
    run_id: str


class SSEDoneEvent(BaseModel):
    type: SSEEventType = SSEEventType.DONE
    run_id: str
    summary: "RunSummary"


class SSEErrorEvent(BaseModel):
    type: SSEEventType = SSEEventType.ERROR
    code: str
    message: str
    run_id: str | None = None


class RunSummary(BaseModel):
    goal_type: str | None = None
    tone: str | None = None
    constraints_applied: list[str] = Field(default_factory=list)
    rag_chunks_used: int = 0
    cag_confidence: float | None = None
    cag_from_cache: bool = False
    tokens_used: int = 0
    latency_ms: int = 0
    template_code: str | None = None


SSEDoneEvent.model_rebuild()


class GoalTypeResponse(BaseModel):
    id: uuid.UUID
    code: str
    label: str
    description: str
    difficulty: str

    model_config = {"from_attributes": True}


class ToneProfileResponse(BaseModel):
    id: uuid.UUID
    code: str
    label: str
    system_prefix: str

    model_config = {"from_attributes": True}


class ContentConstraintResponse(BaseModel):
    id: uuid.UUID
    code: str
    label: str
    description: str

    model_config = {"from_attributes": True}


class WorkflowRunResponse(BaseModel):
    id: uuid.UUID
    submission_id: uuid.UUID
    status: str
    cag_confidence: float | None
    rag_retrieved_doc_ids: list[Any]
    tokens_used: int | None
    latency_ms: int | None
    started_at: Any
    completed_at: Any | None

    model_config = {"from_attributes": True}


class HealthResponse(BaseModel):
    status: str
    db_connected: bool
    version: str
