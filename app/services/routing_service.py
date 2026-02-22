"""DB-driven routing rule evaluation service."""
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.log import get_logger
from app.repositories.routing_rule_repo import RoutingRuleRepository
from app.schemas.internal import CAGContext

logger = get_logger(__name__)

_OPERATORS = {
    "eq": lambda a, b: str(a).lower() == str(b).lower(),
    "neq": lambda a, b: str(a).lower() != str(b).lower(),
    "lt": lambda a, b: float(a) < float(b),
    "lte": lambda a, b: float(a) <= float(b),
    "gte": lambda a, b: float(a) >= float(b),
    "gt": lambda a, b: float(a) > float(b),
    "in": lambda a, b: str(a).lower() in [x.strip().lower() for x in b.split(",")],
}


class RoutingService:
    """Evaluates routing_rules rows against the current workflow context.

    Rules are evaluated in descending priority order. The first match wins.

    Example rule:
        condition_field='goal_type.difficulty', condition_op='eq',
        condition_value='advanced', action='use_template:advanced_path_template'
    """

    def __init__(self, session: AsyncSession) -> None:
        self._repo = RoutingRuleRepository(session)

    async def evaluate(self, cag_context: CAGContext) -> str | None:
        """Return the first matching rule's action, or None if no rule matches."""
        rules = await self._repo.get_active_rules()

        context_values: dict[str, object] = {
            "goal_type.code": cag_context.goal_type_code,
            "goal_type.difficulty": cag_context.goal_type_difficulty,
            "goal_type.label": cag_context.goal_type_label,
            "tone.code": cag_context.tone_code,
            "cag_confidence": cag_context.confidence,
            "cag_use_fallback": cag_context.use_fallback,
        }

        for rule in rules:
            field_value = context_values.get(rule.condition_field)
            if field_value is None:
                continue

            op_fn = _OPERATORS.get(rule.condition_op)
            if op_fn is None:
                logger.warning("unknown_routing_op", op=rule.condition_op, rule=rule.code)
                continue

            try:
                if op_fn(field_value, rule.condition_value):
                    logger.info(
                        "routing_rule_matched",
                        rule=rule.code,
                        field=rule.condition_field,
                        value=field_value,
                        action=rule.action,
                    )
                    return rule.action
            except (ValueError, TypeError) as exc:
                logger.warning(
                    "routing_rule_eval_error",
                    rule=rule.code,
                    error=str(exc),
                )

        return None
