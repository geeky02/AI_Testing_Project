"""Unit tests for CAG semantic matching logic."""
import uuid
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from app.schemas.internal import CAGContext
from app.services.cag_service import CAGService


def _make_goal_type(code: str = "career_change", difficulty: str = "intermediate") -> MagicMock:
    gt = MagicMock()
    gt.id = uuid.uuid4()
    gt.code = code
    gt.label = "Career Change"
    gt.difficulty = difficulty
    gt.system_prefix = "You are a coach."
    return gt


def _make_tone(code: str = "encouraging") -> MagicMock:
    t = MagicMock()
    t.id = uuid.uuid4()
    t.code = code
    t.system_prefix = "You are encouraging."
    t.example_style = "Be warm."
    return t


def _make_constraint(code: str = "no_paid_resources") -> MagicMock:
    c = MagicMock()
    c.id = uuid.uuid4()
    c.code = code
    c.prompt_modifier = "Free resources only."
    return c


class TestCAGServiceMatch:
    def _build_service_with_mocks(
        self,
        goal_types: list[tuple],
        tone_results: list[tuple],
        constraint_results: list[tuple],
        cache_hit=None,
    ) -> tuple[CAGService, MagicMock]:
        session = MagicMock()
        embedding_service = MagicMock()
        embedding_service.embed_text = AsyncMock()

        svc = CAGService.__new__(CAGService)
        svc._goal_type_repo = MagicMock()
        svc._tone_repo = MagicMock()
        svc._constraint_repo = MagicMock()
        svc._cache_repo = MagicMock()
        svc._embedding_service = embedding_service

        svc._goal_type_repo.find_similar = AsyncMock(return_value=goal_types)
        svc._goal_type_repo.get_by_code = AsyncMock(return_value=goal_types[0][0] if goal_types else None)
        svc._tone_repo.find_similar = AsyncMock(return_value=tone_results)
        svc._tone_repo.get_by_code = AsyncMock(return_value=tone_results[0][0] if tone_results else None)
        svc._constraint_repo.find_similar = AsyncMock(return_value=constraint_results)
        svc._constraint_repo.get_by_codes = AsyncMock(return_value=[c for c, _ in constraint_results])
        svc._cache_repo.find_similar = AsyncMock(return_value=cache_hit)
        svc._cache_repo.store = AsyncMock()

        return svc, embedding_service

    @pytest.mark.asyncio
    async def test_happy_path_returns_cag_context(self):
        goal = _make_goal_type()
        tone = _make_tone()
        constraint = _make_constraint()

        svc, _ = self._build_service_with_mocks(
            goal_types=[(goal, 0.92)],
            tone_results=[(tone, 0.88)],
            constraint_results=[(constraint, 0.85)],
        )

        result = await svc.match(
            user_text="I want to switch careers to data science",
            user_embedding=[0.1] * 1536,
        )

        assert isinstance(result, CAGContext)
        assert result.goal_type_code == "career_change"
        assert result.tone_code == "encouraging"
        assert result.constraint_codes == ["no_paid_resources"]
        assert result.from_cache is False

    @pytest.mark.asyncio
    async def test_low_confidence_sets_use_fallback(self):
        goal = _make_goal_type()
        tone = _make_tone()

        svc, _ = self._build_service_with_mocks(
            goal_types=[(goal, 0.60)],
            tone_results=[(tone, 0.55)],
            constraint_results=[],
        )

        result = await svc.match(
            user_text="vague unclear request",
            user_embedding=[0.1] * 1536,
        )

        assert result.use_fallback is True
        assert result.confidence < 0.72

    @pytest.mark.asyncio
    async def test_explicit_goal_type_overrides_semantic_match(self):
        goal = _make_goal_type(code="skill_upgrade")
        tone = _make_tone()

        svc, _ = self._build_service_with_mocks(
            goal_types=[(goal, 1.0)],
            tone_results=[(tone, 0.88)],
            constraint_results=[],
        )

        result = await svc.match(
            user_text="I want to improve my Python skills",
            user_embedding=[0.1] * 1536,
            explicit_goal_type="skill_upgrade",
        )

        svc._goal_type_repo.find_similar.assert_not_called()
        assert result.goal_type_code == "skill_upgrade"

    @pytest.mark.asyncio
    async def test_explicit_tone_skips_semantic_tone_match(self):
        goal = _make_goal_type()
        tone = _make_tone(code="direct")

        svc, _ = self._build_service_with_mocks(
            goal_types=[(goal, 0.9)],
            tone_results=[(tone, 1.0)],
            constraint_results=[],
        )

        result = await svc.match(
            user_text="I want to learn fast",
            user_embedding=[0.1] * 1536,
            explicit_tone="direct",
        )

        svc._tone_repo.find_similar.assert_not_called()
        assert result.tone_code == "direct"

    @pytest.mark.asyncio
    async def test_explicit_constraints_skips_semantic_constraint_match(self):
        goal = _make_goal_type()
        tone = _make_tone()
        constraint = _make_constraint()

        svc, _ = self._build_service_with_mocks(
            goal_types=[(goal, 0.9)],
            tone_results=[(tone, 0.88)],
            constraint_results=[(constraint, 1.0)],
        )

        result = await svc.match(
            user_text="I want to learn for free",
            user_embedding=[0.1] * 1536,
            explicit_constraints=["no_paid_resources"],
        )

        svc._constraint_repo.find_similar.assert_not_called()
        assert "no_paid_resources" in result.constraint_codes

    @pytest.mark.asyncio
    async def test_cache_hit_skips_db_queries(self):
        goal = _make_goal_type()
        tone = _make_tone()

        # Build a fake cache entry
        cache_entry = MagicMock()
        cache_entry.confidence = 0.95
        cache_entry.matched_goal_type_id = goal.id
        cache_entry.matched_tone_id = tone.id
        cache_entry.matched_constraint_ids = []

        svc, _ = self._build_service_with_mocks(
            goal_types=[(goal, 0.9)],
            tone_results=[(tone, 0.88)],
            constraint_results=[],
            cache_hit=cache_entry,
        )

        # Mock the repo lookups needed for cache reconstruction
        svc._goal_type_repo.get_by_id = AsyncMock(return_value=goal)
        svc._tone_repo.get_by_id = AsyncMock(return_value=tone)
        svc._constraint_repo.get_by_codes = AsyncMock(return_value=[])

        result = await svc.match(
            user_text="I want to transition to data science",
            user_embedding=[0.1] * 1536,
        )

        assert result.from_cache is True
        # Verify semantic queries were NOT called (cache was used)
        svc._goal_type_repo.find_similar.assert_not_called()
        svc._tone_repo.find_similar.assert_not_called()
