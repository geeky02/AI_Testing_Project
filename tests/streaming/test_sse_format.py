"""Tests for SSE event format correctness."""
import json

import pytest

from app.schemas.response import (
    RunSummary,
    SSEDoneEvent,
    SSEErrorEvent,
    SSEProgressEvent,
    SSETokenEvent,
)


class TestSSETokenEvent:
    def test_serializes_correctly(self):
        event = SSETokenEvent(content="Hello ", run_id="test-run-id")
        data = json.loads(event.model_dump_json())
        assert data["type"] == "token"
        assert data["content"] == "Hello "
        assert data["run_id"] == "test-run-id"

    def test_sse_formatted_string(self):
        event = SSETokenEvent(content="world", run_id="abc")
        sse = f"data: {event.model_dump_json()}\n\n"
        assert sse.startswith("data: ")
        assert sse.endswith("\n\n")
        parsed = json.loads(sse[6:].strip())
        assert parsed["type"] == "token"


class TestSSEProgressEvent:
    def test_serializes_correctly(self):
        event = SSEProgressEvent(
            step="cag_semantic_match",
            message="Matching your intent...",
            run_id="run-123",
        )
        data = json.loads(event.model_dump_json())
        assert data["type"] == "progress"
        assert data["step"] == "cag_semantic_match"
        assert data["message"] == "Matching your intent..."


class TestSSEDoneEvent:
    def test_serializes_with_summary(self):
        summary = RunSummary(
            goal_type="career_change",
            tone="encouraging",
            constraints_applied=["no_paid_resources"],
            rag_chunks_used=5,
            cag_confidence=0.91,
            cag_from_cache=False,
            tokens_used=847,
            latency_ms=2341,
        )
        event = SSEDoneEvent(run_id="run-456", summary=summary)
        data = json.loads(event.model_dump_json())
        assert data["type"] == "done"
        assert data["summary"]["goal_type"] == "career_change"
        assert data["summary"]["tokens_used"] == 847
        assert data["summary"]["cag_confidence"] == pytest.approx(0.91, abs=0.001)


class TestSSEErrorEvent:
    def test_serializes_with_code_and_message(self):
        event = SSEErrorEvent(
            code="LLM_GENERATION_ERROR",
            message="OpenAI API timeout",
            run_id="run-789",
        )
        data = json.loads(event.model_dump_json())
        assert data["type"] == "error"
        assert data["code"] == "LLM_GENERATION_ERROR"
        assert data["message"] == "OpenAI API timeout"

    def test_run_id_optional(self):
        event = SSEErrorEvent(code="VALIDATION_ERROR", message="Bad input")
        data = json.loads(event.model_dump_json())
        assert data["run_id"] is None


class TestSSEFormatInvariant:
    """Verify that all events produce valid SSE data lines."""

    @pytest.mark.parametrize("event_json,expected_type", [
        (SSETokenEvent(content="x", run_id="r").model_dump_json(), "token"),
        (SSEProgressEvent(step="s", message="m", run_id="r").model_dump_json(), "progress"),
        (SSEErrorEvent(code="E", message="m").model_dump_json(), "error"),
    ])
    def test_all_events_parse_as_valid_json(self, event_json: str, expected_type: str):
        data = json.loads(event_json)
        assert data["type"] == expected_type

    def test_sse_line_ends_with_double_newline(self):
        event = SSETokenEvent(content="tok", run_id="r")
        sse_line = f"data: {event.model_dump_json()}\n\n"
        assert sse_line[-2:] == "\n\n"
