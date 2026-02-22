"""Internal data-transfer objects that flow through the workflow pipeline."""
import uuid
from dataclasses import dataclass, field
from typing import AsyncGenerator


@dataclass
class CAGContext:
    """Resolved structured context from the CAG semantic matching step."""

    goal_type_id: uuid.UUID
    goal_type_code: str
    goal_type_label: str
    goal_type_difficulty: str

    tone_id: uuid.UUID
    tone_code: str
    tone_system_prefix: str
    tone_example_style: str | None

    constraint_ids: list[uuid.UUID]
    constraint_codes: list[str]
    constraint_prompt_modifiers: list[str]

    confidence: float
    use_fallback: bool
    from_cache: bool


@dataclass
class DocumentChunk:
    """A single retrieved knowledge document chunk."""

    id: uuid.UUID
    title: str
    content: str
    source_url: str | None
    chunk_index: int
    similarity: float
    goal_type_id: uuid.UUID | None


@dataclass
class AssembledPrompt:
    """Fully resolved prompt ready for the LLM call."""

    template_id: uuid.UUID
    template_code: str
    template_version: int
    system_prompt: str
    user_prompt: str


@dataclass
class WorkflowState:
    """Shared mutable context threaded through all 6 workflow steps.

    Each step populates its corresponding fields and passes the updated
    state to the next step.
    """

    # ── Initialized from request ──────────────────────────────────────────────
    submission_id: uuid.UUID
    run_id: uuid.UUID
    user_text: str
    requested_goal_type: str | None
    requested_constraints: list[str]
    requested_tone: str | None
    request_metadata: dict

    # ── Step 1: IntakeValidationStep ──────────────────────────────────────────
    user_embedding: list[float] = field(default_factory=list)

    # ── Step 2: CAGSemanticMatchStep ──────────────────────────────────────────
    cag_context: CAGContext | None = None

    # ── Step 3: RAGRetrievalStep ──────────────────────────────────────────────
    retrieved_chunks: list[DocumentChunk] = field(default_factory=list)

    # ── Step 4: PromptConstructionStep ────────────────────────────────────────
    assembled_prompt: AssembledPrompt | None = None

    # ── Step 5/6: LLMGenerationStep + PostProcessingStep ─────────────────────
    llm_stream: AsyncGenerator[str, None] | None = field(default=None, repr=False)
    final_response: str = ""
    tokens_used: int = 0
    latency_ms: int = 0
