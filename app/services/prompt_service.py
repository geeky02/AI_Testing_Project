"""Prompt template loading and variable resolution service.

All prompts live in the database. No prompt string ever appears in Python source code.
"""
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.errors import MissingTemplateVarsError, TemplateNotFoundError
from app.core.log import get_logger
from app.repositories.template_repo import PromptTemplateRepository
from app.schemas.internal import AssembledPrompt, CAGContext, DocumentChunk

logger = get_logger(__name__)

_FALLBACK_TEMPLATE_CODE = "generic_learning_path"


class PromptService:
    """Loads DB templates and resolves all {variable} slots.

    Variable resolution pipeline:
        {tone}              ← cag_context.tone_system_prefix
        {tone_modifier}     ← cag_context.tone_example_style or ""
        {goal_type}         ← cag_context.goal_type_label
        {constraints}       ← joined prompt_modifiers
        {retrieved_context} ← joined chunk.content
        {user_text}         ← user's raw text
    """

    def __init__(self, session: AsyncSession) -> None:
        self._repo = PromptTemplateRepository(session)

    async def build(
        self,
        cag_context: CAGContext,
        retrieved_chunks: list[DocumentChunk],
        user_text: str,
        routing_action: str | None = None,
    ) -> AssembledPrompt:
        """Load the appropriate template and resolve all variables."""

        # ── Select template ───────────────────────────────────────────────────
        template = await self._resolve_template(cag_context, routing_action)

        # ── Build variable context ────────────────────────────────────────────
        constraints_text = self._format_constraints(cag_context)
        retrieved_context = self._format_retrieved_context(retrieved_chunks)

        var_map: dict[str, str] = {
            "tone": cag_context.tone_system_prefix,
            "tone_modifier": cag_context.tone_example_style or "",
            "goal_type": cag_context.goal_type_label,
            "constraints": constraints_text,
            "retrieved_context": retrieved_context,
            "user_text": user_text,
        }

        # ── Validate required vars ────────────────────────────────────────────
        required: list[str] = template.required_vars or []
        missing = [v for v in required if v not in var_map or not var_map[v]]
        if missing:
            raise MissingTemplateVarsError(
                f"Template {template.code!r} missing required variables: {missing}",
                missing=missing,
            )

        # ── Resolve template strings ──────────────────────────────────────────
        try:
            resolved_system = template.system_prompt.format_map(_SafeDict(var_map))
            resolved_user = template.user_template.format_map(_SafeDict(var_map))
        except KeyError as exc:
            raise MissingTemplateVarsError(
                f"Template {template.code!r} has unresolvable variable: {exc}",
                missing=[str(exc)],
            ) from exc

        logger.info(
            "prompt_assembled",
            template_code=template.code,
            template_version=template.version,
            chunks_used=len(retrieved_chunks),
            constraints_count=len(cag_context.constraint_codes),
        )

        return AssembledPrompt(
            template_id=template.id,
            template_code=template.code,
            template_version=template.version,
            system_prompt=resolved_system,
            user_prompt=resolved_user,
        )

    async def _resolve_template(
        self, cag_context: CAGContext, routing_action: str | None
    ) -> object:
        """Determine which template to load, applying routing overrides."""
        # Priority 1: routing rule override
        if routing_action and routing_action.startswith("use_template:"):
            template_code = routing_action.split(":", 1)[1]
            template = await self._repo.get_by_code(template_code)
            if template:
                return template
            logger.warning("routing_template_not_found", code=template_code)

        # Priority 2: fallback template (low confidence)
        if cag_context.use_fallback:
            template = await self._repo.get_by_code(_FALLBACK_TEMPLATE_CODE)
            if template:
                return template

        # Priority 3: goal-type specific template
        template = await self._repo.get_for_goal_type(cag_context.goal_type_id)
        if template:
            return template

        # Priority 4: universal template
        template = await self._repo.get_universal()
        if template:
            return template

        raise TemplateNotFoundError(
            f"No active prompt template found for goal_type={cag_context.goal_type_code!r}"
        )

    @staticmethod
    def _format_constraints(cag_context: CAGContext) -> str:
        if not cag_context.constraint_prompt_modifiers:
            return "No specific constraints."
        return "\n".join(f"- {mod}" for mod in cag_context.constraint_prompt_modifiers)

    @staticmethod
    def _format_retrieved_context(chunks: list[DocumentChunk]) -> str:
        if not chunks:
            return "No additional context available."
        parts = []
        for i, chunk in enumerate(chunks, 1):
            parts.append(
                f"[Resource {i}: {chunk.title}]\n{chunk.content}"
                + (f"\nSource: {chunk.source_url}" if chunk.source_url else "")
            )
        return "\n\n---\n\n".join(parts)


class _SafeDict(dict):  # type: ignore[type-arg]
    """dict subclass that returns '{key}' for missing keys instead of raising KeyError."""

    def __missing__(self, key: str) -> str:
        return f"{{{key}}}"
