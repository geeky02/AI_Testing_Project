"""Tests for ContextAssembler — AI-generated from the CONTEXT_PIPELINE.md spec.

Generation prompt used:
    "Generate pytest unit tests for ContextAssembler.assemble().
     Test the three-layer pipeline:
     1. CAG layer: verify cag_matches populated from CAGContext
     2. RAG layer: verify rag_matches populated from retrieved_chunks
     3. Template layer: verify variable_resolutions sourced from correct tables
     4. Audit dict: verify to_audit_dict() produces expected structure
     Mock all DB and embedding dependencies. Use conftest fixtures."
"""
import uuid
from datetime import datetime, timezone
from unittest.mock import AsyncMock, patch

import pytest

from app.schemas.context import ContextBundle
from app.schemas.internal import (
    AssembledPrompt,
    CAGContext,
    DocumentChunk,
    WorkflowState,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def goal_type_id() -> uuid.UUID:
    return uuid.uuid4()


@pytest.fixture
def tone_id() -> uuid.UUID:
    return uuid.uuid4()


@pytest.fixture
def constraint_id_1() -> uuid.UUID:
    return uuid.uuid4()


@pytest.fixture
def template_id() -> uuid.UUID:
    return uuid.uuid4()


@pytest.fixture
def sample_cag_context(goal_type_id, tone_id, constraint_id_1) -> CAGContext:
    return CAGContext(
        goal_type_id=goal_type_id,
        goal_type_code="career_change",
        goal_type_label="Career Change",
        goal_type_difficulty="intermediate",
        tone_id=tone_id,
        tone_code="encouraging",
        tone_system_prefix="You are a warm, supportive career coach",
        tone_example_style="Use friendly, motivating language",
        constraint_ids=[constraint_id_1],
        constraint_codes=["no_paid_resources"],
        constraint_prompt_modifiers=["IMPORTANT: Only recommend free resources."],
        confidence=0.89,
        from_cache=False,
        use_fallback=False,
    )


@pytest.fixture
def sample_doc_chunk(goal_type_id) -> DocumentChunk:
    return DocumentChunk(
        id=uuid.uuid4(),
        title="Data Science Career Guide",
        content="Transitioning into data science from another field requires Python and statistics...",
        chunk_index=0,
        similarity=0.93,
        source_url="https://example.com/ds-guide",
        goal_type_id=goal_type_id,
    )


@pytest.fixture
def sample_assembled_prompt(template_id) -> AssembledPrompt:
    return AssembledPrompt(
        template_id=template_id,
        template_code="career_change_template",
        template_version=1,
        system_prompt="You are a warm, supportive career coach. Use friendly, motivating language.",
        user_prompt="Career Transition Request: I want to switch to data science...",
    )


@pytest.fixture
def sample_workflow_state(
    sample_cag_context,
    sample_doc_chunk,
    sample_assembled_prompt,
) -> WorkflowState:
    state = WorkflowState(
            run_id=uuid.uuid4(),
            submission_id=uuid.uuid4(),
            user_text="I want to switch to data science",
            requested_goal_type="career_change",
            requested_tone="encouraging",
            requested_constraints=["no_paid_resources"],
            request_metadata={},
        )
    state.cag_context = sample_cag_context
    state.retrieved_chunks = [sample_doc_chunk]
    state.assembled_prompt = sample_assembled_prompt
    return state


# ── CAG Layer Tests ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_assemble_cag_layer_populates_goal_type_match(
    sample_workflow_state, sample_cag_context
):
    """CAG layer must add a goal_types match to cag_matches."""
    from app.services.context_assembler import ContextAssembler

    with (
        patch("app.services.context_assembler.CAGService"),
        patch("app.services.context_assembler.RAGService"),
        patch("app.services.context_assembler.PromptService"),
        patch("app.services.context_assembler.RoutingService") as mock_routing_cls,
    ):
        mock_routing_cls.return_value.evaluate = AsyncMock(return_value=None)

        assembler = ContextAssembler(
            session=AsyncMock(),
            embedding_service=AsyncMock(),
        )

        bundle = ContextBundle(
            run_id=sample_workflow_state.run_id,
            submission_id=sample_workflow_state.submission_id,
            user_text=sample_workflow_state.user_text,
            assembled_at=datetime.now(timezone.utc),
        )

        result = await assembler._assemble_cag_layer(sample_workflow_state, bundle)

    goal_matches = [m for m in result.cag_matches if m.source_table == "goal_types"]
    assert len(goal_matches) == 1
    assert goal_matches[0].matched_value == "career_change"
    assert goal_matches[0].row_id == sample_cag_context.goal_type_id


@pytest.mark.asyncio
async def test_assemble_cag_layer_populates_tone_match(
    sample_workflow_state, sample_cag_context
):
    """CAG layer must add a tone_profiles match with system_prefix as contribution."""
    from app.services.context_assembler import ContextAssembler

    with (
        patch("app.services.context_assembler.CAGService"),
        patch("app.services.context_assembler.RAGService"),
        patch("app.services.context_assembler.PromptService"),
        patch("app.services.context_assembler.RoutingService") as mock_routing_cls,
    ):
        mock_routing_cls.return_value.evaluate = AsyncMock(return_value=None)

        assembler = ContextAssembler(
            session=AsyncMock(),
            embedding_service=AsyncMock(),
        )

        bundle = ContextBundle(
            run_id=sample_workflow_state.run_id,
            submission_id=sample_workflow_state.submission_id,
            user_text=sample_workflow_state.user_text,
            assembled_at=datetime.now(timezone.utc),
        )

        result = await assembler._assemble_cag_layer(sample_workflow_state, bundle)

    tone_matches = [m for m in result.cag_matches if m.source_table == "tone_profiles"]
    assert len(tone_matches) == 1
    assert tone_matches[0].prompt_contribution == sample_cag_context.tone_system_prefix


@pytest.mark.asyncio
async def test_assemble_cag_layer_populates_constraint_matches(
    sample_workflow_state, sample_cag_context
):
    """CAG layer must add one match per constraint."""
    from app.services.context_assembler import ContextAssembler

    with (
        patch("app.services.context_assembler.CAGService"),
        patch("app.services.context_assembler.RAGService"),
        patch("app.services.context_assembler.PromptService"),
        patch("app.services.context_assembler.RoutingService") as mock_routing_cls,
    ):
        mock_routing_cls.return_value.evaluate = AsyncMock(return_value=None)

        assembler = ContextAssembler(
            session=AsyncMock(),
            embedding_service=AsyncMock(),
        )

        bundle = ContextBundle(
            run_id=sample_workflow_state.run_id,
            submission_id=sample_workflow_state.submission_id,
            user_text=sample_workflow_state.user_text,
            assembled_at=datetime.now(timezone.utc),
        )

        result = await assembler._assemble_cag_layer(sample_workflow_state, bundle)

    constraint_matches = [
        m for m in result.cag_matches if m.source_table == "content_constraints"
    ]
    assert len(constraint_matches) == len(sample_cag_context.constraint_ids)
    assert constraint_matches[0].matched_value == "no_paid_resources"


# ── RAG Layer Tests ───────────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_assemble_rag_layer_populates_chunk_matches(
    sample_workflow_state, sample_doc_chunk
):
    """RAG layer must map each retrieved chunk to a KnowledgeChunkMatch."""
    from app.services.context_assembler import ContextAssembler

    with (
        patch("app.services.context_assembler.CAGService"),
        patch("app.services.context_assembler.RAGService"),
        patch("app.services.context_assembler.PromptService"),
        patch("app.services.context_assembler.RoutingService"),
    ):
        assembler = ContextAssembler(
            session=AsyncMock(),
            embedding_service=AsyncMock(),
        )

        bundle = ContextBundle(
            run_id=sample_workflow_state.run_id,
            submission_id=sample_workflow_state.submission_id,
            user_text=sample_workflow_state.user_text,
            assembled_at=datetime.now(timezone.utc),
        )

        result = await assembler._assemble_rag_layer(sample_workflow_state, bundle)

    assert len(result.rag_matches) == 1
    chunk = result.rag_matches[0]
    assert chunk.title == "Data Science Career Guide"
    assert chunk.similarity_score == pytest.approx(0.93)
    assert chunk.content_preview == sample_doc_chunk.content[:200]


@pytest.mark.asyncio
async def test_assemble_rag_layer_with_empty_chunks(sample_workflow_state):
    """RAG layer with no retrieved chunks must produce empty rag_matches."""
    from app.services.context_assembler import ContextAssembler

    sample_workflow_state.retrieved_chunks = []

    with (
        patch("app.services.context_assembler.CAGService"),
        patch("app.services.context_assembler.RAGService"),
        patch("app.services.context_assembler.PromptService"),
        patch("app.services.context_assembler.RoutingService"),
    ):
        assembler = ContextAssembler(
            session=AsyncMock(),
            embedding_service=AsyncMock(),
        )

        bundle = ContextBundle(
            run_id=sample_workflow_state.run_id,
            submission_id=sample_workflow_state.submission_id,
            user_text=sample_workflow_state.user_text,
            assembled_at=datetime.now(timezone.utc),
        )

        result = await assembler._assemble_rag_layer(sample_workflow_state, bundle)

    assert result.rag_matches == []


# ── Template Layer Tests ──────────────────────────────────────────────────────

@pytest.mark.asyncio
async def test_assemble_template_layer_records_variable_sources(
    sample_workflow_state, sample_cag_context, sample_assembled_prompt
):
    """Template layer must record the DB source for each {variable} slot."""
    from app.services.context_assembler import ContextAssembler

    with (
        patch("app.services.context_assembler.CAGService"),
        patch("app.services.context_assembler.RAGService"),
        patch("app.services.context_assembler.PromptService"),
        patch("app.services.context_assembler.RoutingService") as mock_routing_cls,
    ):
        mock_routing_cls.return_value.evaluate = AsyncMock(
            return_value="use_template:career_change_template"
        )

        assembler = ContextAssembler(
            session=AsyncMock(),
            embedding_service=AsyncMock(),
        )

        bundle = ContextBundle(
            run_id=sample_workflow_state.run_id,
            submission_id=sample_workflow_state.submission_id,
            user_text=sample_workflow_state.user_text,
            assembled_at=datetime.now(timezone.utc),
        )

        result = await assembler._assemble_template_layer(sample_workflow_state, bundle)

    assert result.template_resolution is not None
    resolutions = result.template_resolution.variable_resolutions

    assert "tone" in resolutions
    assert resolutions["tone"].source == "tone_profiles.system_prefix"
    assert resolutions["tone"].source_row_id == sample_cag_context.tone_id

    assert "goal_type" in resolutions
    assert resolutions["goal_type"].source == "goal_types.label"

    assert "retrieved_context" in resolutions
    assert "knowledge_documents" in resolutions["retrieved_context"].source

    assert "user_text" in resolutions
    assert resolutions["user_text"].source == "submissions.user_text"


# ── Audit Dict Tests ──────────────────────────────────────────────────────────

def test_context_bundle_audit_dict_structure():
    """to_audit_dict() must produce a JSON-serializable dict with expected keys."""
    from app.schemas.context import ContextBundle, ReferenceMatch, KnowledgeChunkMatch

    bundle = ContextBundle(
        run_id=uuid.uuid4(),
        submission_id=uuid.uuid4(),
        user_text="test",
        assembled_at=datetime.now(timezone.utc),
        cag_confidence=0.85,
        cag_from_cache=False,
        cag_matches=[
            ReferenceMatch(
                source_table="goal_types",
                row_id=uuid.uuid4(),
                field_matched="code",
                matched_value="career_change",
                similarity_score=0.92,
                from_cache=False,
                prompt_contribution="goal_type = Career Change",
            )
        ],
        rag_matches=[
            KnowledgeChunkMatch(
                document_id=uuid.uuid4(),
                title="Guide",
                chunk_index=0,
                similarity_score=0.88,
                token_count=None,
                source_url=None,
                content_preview="Some content...",
                full_content="Some full content here",
            )
        ],
    )

    audit = bundle.to_audit_dict()

    assert "run_id" in audit
    assert "cag" in audit
    assert "rag" in audit
    assert "template" in audit
    assert "metrics" in audit

    assert audit["cag"]["confidence"] == pytest.approx(0.85)
    assert len(audit["cag"]["matches"]) == 1
    assert audit["cag"]["matches"][0]["table"] == "goal_types"
    assert len(audit["rag"]["chunks"]) == 1
    assert audit["rag"]["chunks"][0]["title"] == "Guide"


def test_context_bundle_audit_dict_is_json_serializable():
    """Audit dict must be fully JSON-serializable (no UUID, datetime objects)."""
    import json
    from app.schemas.context import ContextBundle

    bundle = ContextBundle(
        run_id=uuid.uuid4(),
        submission_id=uuid.uuid4(),
        user_text="test",
    )

    audit = bundle.to_audit_dict()
    # Should not raise
    json_str = json.dumps(audit)
    assert isinstance(json_str, str)
