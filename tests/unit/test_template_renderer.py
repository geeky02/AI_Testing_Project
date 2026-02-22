"""Unit tests for prompt template variable resolution."""
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.schemas.internal import AssembledPrompt, CAGContext, DocumentChunk
from app.services.prompt_service import PromptService, _SafeDict


class TestSafeDict:
    def test_returns_value_for_known_key(self):
        d = _SafeDict({"tone": "encouraging"})
        assert d["tone"] == "encouraging"

    def test_returns_placeholder_for_unknown_key(self):
        d = _SafeDict({"tone": "encouraging"})
        assert d["unknown_var"] == "{unknown_var}"

    def test_does_not_raise_key_error(self):
        d = _SafeDict({})
        result = "{tone} helps {goal_type}".format_map(d)
        assert result == "{tone} helps {goal_type}"


class TestPromptServiceFormatting:
    """Tests for static formatting methods — no DB required."""

    def test_format_constraints_with_modifiers(self, sample_cag_context: CAGContext):
        result = PromptService._format_constraints(sample_cag_context)
        assert "Only recommend completely free resources." in result
        assert result.startswith("- ")

    def test_format_constraints_empty(self, sample_cag_context: CAGContext):
        ctx = CAGContext(
            **{
                **sample_cag_context.__dict__,
                "constraint_prompt_modifiers": [],
            }
        )
        result = PromptService._format_constraints(ctx)
        assert result == "No specific constraints."

    def test_format_retrieved_context_with_chunks(
        self, sample_document_chunks: list[DocumentChunk]
    ):
        result = PromptService._format_retrieved_context(sample_document_chunks)
        assert "[Resource 1:" in result
        assert "[Resource 2:" in result
        assert "---" in result
        assert "Data Science Career Guide" in result

    def test_format_retrieved_context_empty(self):
        result = PromptService._format_retrieved_context([])
        assert result == "No additional context available."

    def test_format_retrieved_context_includes_source_url(
        self, sample_document_chunks: list[DocumentChunk]
    ):
        result = PromptService._format_retrieved_context(sample_document_chunks)
        assert "https://example.com/guide" in result


class TestRequiredVarsValidation:
    """Test that missing required_vars raise MissingTemplateVarsError."""

    @pytest.mark.asyncio
    async def test_missing_var_raises_error(
        self, sample_cag_context: CAGContext, sample_document_chunks: list[DocumentChunk]
    ):
        from app.core.errors import MissingTemplateVarsError

        service = PromptService.__new__(PromptService)
        service._repo = AsyncMock()

        mock_template = MagicMock()
        mock_template.id = uuid.uuid4()
        mock_template.code = "test_template"
        mock_template.version = 1
        mock_template.system_prompt = "System: {tone}"
        mock_template.user_template = "User: {user_text}"
        # Require a variable that will be empty (goal_type_code is not in var_map)
        mock_template.required_vars = ["tone", "user_text", "nonexistent_required_var"]

        service._repo.get_for_goal_type = AsyncMock(return_value=mock_template)
        service._repo.get_universal = AsyncMock(return_value=None)
        service._repo.get_by_code = AsyncMock(return_value=None)

        with pytest.raises(MissingTemplateVarsError) as exc_info:
            await service.build(
                cag_context=sample_cag_context,
                retrieved_chunks=sample_document_chunks,
                user_text="I want to learn Python",
            )
        assert "nonexistent_required_var" in exc_info.value.missing
