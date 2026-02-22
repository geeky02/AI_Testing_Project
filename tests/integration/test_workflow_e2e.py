"""End-to-end workflow tests with all steps mocked except orchestration logic."""
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.schemas.internal import (
    AssembledPrompt,
    CAGContext,
    DocumentChunk,
    WorkflowState,
)
from app.schemas.request import GenerateRequest


def _make_mock_services():
    """Build a complete set of mock services."""
    import uuid as _uuid

    # CAG context
    cag_ctx = CAGContext(
        goal_type_id=_uuid.uuid4(),
        goal_type_code="career_change",
        goal_type_label="Career Change",
        goal_type_difficulty="intermediate",
        tone_id=_uuid.uuid4(),
        tone_code="encouraging",
        tone_system_prefix="You are encouraging.",
        tone_example_style=None,
        constraint_ids=[],
        constraint_codes=[],
        constraint_prompt_modifiers=[],
        confidence=0.89,
        use_fallback=False,
        from_cache=False,
    )

    chunks = [
        DocumentChunk(
            id=_uuid.uuid4(), title="Guide", content="Learn Python first.",
            source_url=None, chunk_index=0, similarity=0.90,
            goal_type_id=_uuid.uuid4(),
        )
    ]

    prompt = AssembledPrompt(
        template_id=_uuid.uuid4(),
        template_code="career_change_template",
        template_version=1,
        system_prompt="You are a coach.",
        user_prompt="Help with: I want to become a data scientist.",
    )

    svc = MagicMock()
    svc.embedding_service.embed_text = AsyncMock(return_value=[0.1] * 1536)
    svc.cag_service.match = AsyncMock(return_value=cag_ctx)
    svc.rag_service.retrieve = AsyncMock(return_value=chunks)
    svc.prompt_service.build = AsyncMock(return_value=prompt)
    svc.routing_service.evaluate = AsyncMock(return_value=None)

    # Mock LLM streaming
    async def _token_gen():
        for token in ["Here ", "is ", "your ", "path."]:
            yield token

    svc.llm_service.stream = AsyncMock(return_value=(_token_gen(), MagicMock(tokens_used=42)))

    # Repos
    submission = MagicMock()
    submission.id = _uuid.uuid4()
    run = MagicMock()
    run.id = _uuid.uuid4()

    svc.submission_repo.create = AsyncMock(return_value=submission)
    svc.submission_repo.mark_running = AsyncMock()
    svc.submission_repo.mark_completed = AsyncMock()
    svc.submission_repo.mark_failed = AsyncMock()
    svc.workflow_run_repo.create = AsyncMock(return_value=run)
    svc.workflow_run_repo.advance_step = AsyncMock()
    svc.workflow_run_repo.update_cag_result = AsyncMock()
    svc.workflow_run_repo.update_rag_result = AsyncMock()
    svc.workflow_run_repo.update_template = AsyncMock()
    svc.workflow_run_repo.complete = AsyncMock()
    svc.workflow_run_repo.fail = AsyncMock()
    svc.ip_hash = None

    return svc


class TestWorkflowE2E:
    @pytest.mark.asyncio
    async def test_full_workflow_produces_sse_events(self):
        from app.workflows.learning_path_workflow import _learning_path_pipeline
        from agno.workflow import Workflow

        svc = _make_mock_services()
        request = GenerateRequest(
            user_text="I want to transition to a data science career.",
            goal_type="career_change",
            tone="encouraging",
        )

        workflow = Workflow(
            name="test",
            session_state={"services": svc, "request": request},
        )

        events = []
        async for sse_line in await _learning_path_pipeline(workflow, None):
            events.append(sse_line)

        assert len(events) > 0

        # Must contain at least one token event
        token_events = [e for e in events if '"type":"token"' in e or '"type": "token"' in e]
        assert len(token_events) > 0

        # Must contain a done event
        done_events = [e for e in events if '"type":"done"' in e or '"type": "done"' in e]
        assert len(done_events) == 1

    @pytest.mark.asyncio
    async def test_workflow_marks_run_completed_in_db(self):
        from app.workflows.learning_path_workflow import _learning_path_pipeline
        from agno.workflow import Workflow

        svc = _make_mock_services()
        request = GenerateRequest(
            user_text="I want to transition to a data science career.",
            goal_type="career_change",
        )

        workflow = Workflow(
            name="test",
            session_state={"services": svc, "request": request},
        )

        # Consume the stream
        async for _ in await _learning_path_pipeline(workflow, None):
            pass

        svc.workflow_run_repo.complete.assert_called_once()
        svc.submission_repo.mark_completed.assert_called_once()

    @pytest.mark.asyncio
    async def test_workflow_emits_progress_events_for_each_step(self):
        from app.workflows.learning_path_workflow import _learning_path_pipeline
        from agno.workflow import Workflow
        import json

        svc = _make_mock_services()
        request = GenerateRequest(
            user_text="I want to learn machine learning from scratch.",
            goal_type="exploration",
        )

        workflow = Workflow(
            name="test",
            session_state={"services": svc, "request": request},
        )

        events = []
        async for sse_line in await _learning_path_pipeline(workflow, None):
            if sse_line.startswith("data: "):
                data = json.loads(sse_line[6:].strip())
                events.append(data)

        progress_events = [e for e in events if e["type"] == "progress"]
        step_names = [e["step"] for e in progress_events]

        assert "intake_validation" in step_names
        assert "cag_semantic_match" in step_names
        assert "rag_retrieval" in step_names
        assert "prompt_construction" in step_names

    @pytest.mark.asyncio
    async def test_workflow_emits_error_event_on_llm_failure(self):
        from app.workflows.learning_path_workflow import _learning_path_pipeline
        from agno.workflow import Workflow
        from app.core.errors import LLMGenerationError
        import json

        svc = _make_mock_services()
        svc.llm_service.stream = AsyncMock(
            side_effect=LLMGenerationError("Model unavailable")
        )

        request = GenerateRequest(
            user_text="I want to learn machine learning.",
            goal_type="skill_upgrade",
        )

        workflow = Workflow(
            name="test",
            session_state={"services": svc, "request": request},
        )

        events = []
        async for sse_line in await _learning_path_pipeline(workflow, None):
            if sse_line.startswith("data: "):
                data = json.loads(sse_line[6:].strip())
                events.append(data)

        error_events = [e for e in events if e["type"] == "error"]
        assert len(error_events) >= 1
