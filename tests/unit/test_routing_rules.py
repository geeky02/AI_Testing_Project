"""Unit tests for DB-driven routing rule evaluation."""
import uuid
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.schemas.internal import CAGContext
from app.services.routing_service import RoutingService, _OPERATORS


def _make_rule(
    condition_field: str,
    condition_op: str,
    condition_value: str,
    action: str,
    priority: int = 0,
) -> MagicMock:
    rule = MagicMock()
    rule.code = "test_rule"
    rule.condition_field = condition_field
    rule.condition_op = condition_op
    rule.condition_value = condition_value
    rule.action = action
    rule.priority = priority
    return rule


class TestOperators:
    def test_eq_matches_case_insensitive(self):
        assert _OPERATORS["eq"]("Advanced", "advanced") is True

    def test_eq_does_not_match(self):
        assert _OPERATORS["eq"]("beginner", "advanced") is False

    def test_gte_matches(self):
        assert _OPERATORS["gte"](0.80, "0.72") is True

    def test_lt_matches(self):
        assert _OPERATORS["lt"](0.65, "0.72") is True

    def test_in_matches(self):
        assert _OPERATORS["in"]("career_change", "career_change,skill_upgrade") is True

    def test_in_no_match(self):
        assert _OPERATORS["in"]("exploration", "career_change,skill_upgrade") is False


class TestRoutingService:
    def _build_service(self, rules: list) -> RoutingService:
        svc = RoutingService.__new__(RoutingService)
        svc._repo = MagicMock()
        svc._repo.get_active_rules = AsyncMock(return_value=rules)
        return svc

    @pytest.mark.asyncio
    async def test_returns_none_when_no_rules_match(self, sample_cag_context: CAGContext):
        rule = _make_rule(
            condition_field="goal_type.difficulty",
            condition_op="eq",
            condition_value="advanced",  # context has intermediate
            action="use_template:advanced_path_template",
        )
        svc = self._build_service([rule])
        result = await svc.evaluate(sample_cag_context)
        assert result is None

    @pytest.mark.asyncio
    async def test_returns_action_on_match(self, sample_cag_context: CAGContext):
        rule = _make_rule(
            condition_field="goal_type.difficulty",
            condition_op="eq",
            condition_value="intermediate",
            action="use_template:career_change_template",
            priority=10,
        )
        svc = self._build_service([rule])
        result = await svc.evaluate(sample_cag_context)
        assert result == "use_template:career_change_template"

    @pytest.mark.asyncio
    async def test_high_priority_rule_wins(self, sample_cag_context: CAGContext):
        low_priority = _make_rule(
            "goal_type.difficulty", "eq", "intermediate",
            action="use_template:generic", priority=1
        )
        high_priority = _make_rule(
            "goal_type.code", "eq", "career_change",
            action="use_template:career_change_template", priority=10
        )
        # Rules come in priority-desc order from DB
        svc = self._build_service([high_priority, low_priority])
        result = await svc.evaluate(sample_cag_context)
        assert result == "use_template:career_change_template"

    @pytest.mark.asyncio
    async def test_fallback_rule_triggers_on_low_confidence(self):
        from app.schemas.internal import CAGContext
        low_conf_ctx = CAGContext(
            goal_type_id=uuid.uuid4(), goal_type_code="career_change",
            goal_type_label="Career Change", goal_type_difficulty="intermediate",
            tone_id=uuid.uuid4(), tone_code="encouraging",
            tone_system_prefix="Be supportive.", tone_example_style=None,
            constraint_ids=[], constraint_codes=[], constraint_prompt_modifiers=[],
            confidence=0.55, use_fallback=True, from_cache=False,
        )
        rule = _make_rule(
            "cag_use_fallback", "eq", "True",
            action="use_template:generic_learning_path", priority=20
        )
        svc = self._build_service([rule])
        result = await svc.evaluate(low_conf_ctx)
        assert result == "use_template:generic_learning_path"

    @pytest.mark.asyncio
    async def test_unknown_operator_is_skipped(self, sample_cag_context: CAGContext):
        rule = _make_rule(
            "goal_type.code", "UNKNOWN_OP", "career_change",
            action="use_template:something", priority=10
        )
        svc = self._build_service([rule])
        result = await svc.evaluate(sample_cag_context)
        assert result is None
