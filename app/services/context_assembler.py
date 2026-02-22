"""ContextAssembler — the central service that orchestrates the full
multi-source context pipeline.

This service makes explicit how data from three distinct DB layers is
combined into a single, fully-traced prompt:

    Layer 1 — CAG (Reference Tables)
        goal_types, tone_profiles, content_constraints, routing_rules
        → Semantic matching against user_text embedding
        → Provides: goal, tone, constraints, template routing action

    Layer 2 — RAG (Knowledge Documents)
        knowledge_documents (chunked, embedded)
        → pgvector cosine similarity search
        → Provides: domain knowledge, resource recommendations, context

    Layer 3 — Templates (Prompt Templates)
        prompt_templates
        → DB-driven variable slots: {tone}, {goal_type}, {constraints},
          {retrieved_context}, {user_text}
        → Provides: the assembled system + user prompt

The ContextBundle produced here is the single source of truth for
what reached the LLM and why.

Usage:
    assembler = ContextAssembler(session, embedding_service)
    bundle = await assembler.assemble(state)
    # bundle.to_audit_dict() → full trace of every data source
"""
import uuid
from datetime import datetime, timezone

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.log import get_logger
from app.schemas.context import (
    ContextBundle,
    KnowledgeChunkMatch,
    ReferenceMatch,
    TemplateResolution,
    VariableResolution,
)
from app.schemas.internal import (
    AssembledPrompt,
    CAGContext,
    DocumentChunk,
    WorkflowState,
)
from app.services.cag_service import CAGService
from app.services.embedding_service import EmbeddingService
from app.services.prompt_service import PromptService
from app.services.rag_service import RAGService
from app.services.routing_service import RoutingService

logger = get_logger(__name__)


class ContextAssembler:
    """Orchestrates CAG + RAG + Template layers into a ContextBundle.

    This is intentionally a higher-level service that composes the
    three individual services. It adds full tracing so the prompt
    construction is auditable at the variable level.
    """

    def __init__(
        self,
        session: AsyncSession,
        embedding_service: EmbeddingService,
    ) -> None:
        self._cag = CAGService(session=session, embedding_service=embedding_service)
        self._rag = RAGService(session=session)
        self._prompt = PromptService(session=session)
        self._routing = RoutingService(session=session)
        self._embedding = embedding_service

    async def assemble(self, state: WorkflowState) -> ContextBundle:
        """Run the full three-layer pipeline and return a ContextBundle.

        This method is called from the workflow when you need the full
        auditable trace. For production streaming, the individual step
        functions are called separately (they are faster).
        """
        bundle = ContextBundle(
            run_id=state.run_id,
            submission_id=state.submission_id,
            user_text=state.user_text,
            assembled_at=datetime.now(timezone.utc),
        )

        # ── Layer 1: CAG ──────────────────────────────────────────────────────
        bundle = await self._assemble_cag_layer(state, bundle)

        # ── Layer 2: RAG ──────────────────────────────────────────────────────
        bundle = await self._assemble_rag_layer(state, bundle)

        # ── Layer 3: Template ─────────────────────────────────────────────────
        bundle = await self._assemble_template_layer(state, bundle)

        # ── Metrics ───────────────────────────────────────────────────────────
        bundle.total_context_tokens = self._estimate_tokens(bundle)

        logger.info(
            "context_bundle_assembled",
            run_id=str(state.run_id),
            cag_matches=len(bundle.cag_matches),
            rag_chunks=len(bundle.rag_matches),
            template_code=(
                bundle.template_resolution.template_code
                if bundle.template_resolution
                else None
            ),
            total_context_tokens=bundle.total_context_tokens,
        )

        return bundle

    async def _assemble_cag_layer(
        self, state: WorkflowState, bundle: ContextBundle
    ) -> ContextBundle:
        """Layer 1: Match reference table rows via pgvector cosine similarity.

        Data sources:
            goal_types.embedding    → cosine match → goal_type selection
            tone_profiles.embedding → cosine match → tone selection
            content_constraints.embedding → cosine match → constraint selection
        """
        if state.cag_context is None:
            raise ValueError("CAG context must be set before assembling bundle")

        ctx: CAGContext = state.cag_context
        bundle.cag_confidence = ctx.confidence
        bundle.cag_from_cache = ctx.from_cache

        # Goal type match trace
        bundle.cag_matches.append(
            ReferenceMatch(
                source_table="goal_types",
                row_id=ctx.goal_type_id,
                field_matched="code",
                matched_value=ctx.goal_type_code,
                similarity_score=ctx.confidence,  # aggregate; individual not stored on state
                from_cache=ctx.from_cache,
                prompt_contribution=f"goal_type = {ctx.goal_type_label}",
            )
        )

        # Tone match trace
        bundle.cag_matches.append(
            ReferenceMatch(
                source_table="tone_profiles",
                row_id=ctx.tone_id,
                field_matched="code",
                matched_value=ctx.tone_code,
                similarity_score=ctx.confidence,
                from_cache=ctx.from_cache,
                prompt_contribution=ctx.tone_system_prefix,
            )
        )

        # Constraint match traces
        for cid, ccode, cmod in zip(
            ctx.constraint_ids,
            ctx.constraint_codes,
            ctx.constraint_prompt_modifiers,
        ):
            bundle.cag_matches.append(
                ReferenceMatch(
                    source_table="content_constraints",
                    row_id=cid,
                    field_matched="code",
                    matched_value=ccode,
                    similarity_score=ctx.confidence,
                    from_cache=ctx.from_cache,
                    prompt_contribution=cmod,
                )
            )

        return bundle

    async def _assemble_rag_layer(
        self, state: WorkflowState, bundle: ContextBundle
    ) -> ContextBundle:
        """Layer 2: Retrieve relevant knowledge chunks via pgvector.

        Data source:
            knowledge_documents.embedding → cosine similarity → top-k chunks
        """
        for chunk in state.retrieved_chunks:
            bundle.rag_matches.append(
                KnowledgeChunkMatch(
                    document_id=chunk.id,
                    title=chunk.title,
                    chunk_index=chunk.chunk_index,
                    similarity_score=chunk.similarity,
                    token_count=None,
                    source_url=chunk.source_url,
                    content_preview=chunk.content[:200],
                    full_content=chunk.content,
                )
            )

        return bundle

    async def _assemble_template_layer(
        self, state: WorkflowState, bundle: ContextBundle
    ) -> ContextBundle:
        """Layer 3: Load DB template and record every variable resolution.

        Data source:
            prompt_templates.system_prompt   → resolved with {tone}
            prompt_templates.user_template   → resolved with all variables
        Each {variable} is traced to its exact DB source.
        """
        if state.assembled_prompt is None or state.cag_context is None:
            return bundle

        ctx = state.cag_context
        prompt = state.assembled_prompt

        # Evaluate routing action
        routing_action = await self._routing.evaluate(ctx)

        # Record each variable resolution with its origin
        variables: dict[str, VariableResolution] = {
            "tone": VariableResolution(
                variable_name="tone",
                resolved_value=ctx.tone_system_prefix,
                source="tone_profiles.system_prefix",
                source_row_id=ctx.tone_id,
            ),
            "tone_modifier": VariableResolution(
                variable_name="tone_modifier",
                resolved_value=ctx.tone_example_style or "",
                source="tone_profiles.example_style",
                source_row_id=ctx.tone_id,
            ),
            "goal_type": VariableResolution(
                variable_name="goal_type",
                resolved_value=ctx.goal_type_label,
                source="goal_types.label",
                source_row_id=ctx.goal_type_id,
            ),
            "constraints": VariableResolution(
                variable_name="constraints",
                resolved_value="\n".join(ctx.constraint_prompt_modifiers)
                or "No specific constraints.",
                source="content_constraints.prompt_modifier (joined)",
                source_row_id=None,
            ),
            "retrieved_context": VariableResolution(
                variable_name="retrieved_context",
                resolved_value="\n\n---\n\n".join(c.content for c in state.retrieved_chunks)
                or "No additional context available.",
                source="knowledge_documents.content (top-k chunks)",
                source_row_id=None,
            ),
            "user_text": VariableResolution(
                variable_name="user_text",
                resolved_value=state.user_text,
                source="submissions.user_text",
                source_row_id=state.submission_id,
            ),
        }

        bundle.template_resolution = TemplateResolution(
            template_id=prompt.template_id,
            template_code=prompt.template_code,
            template_version=prompt.template_version,
            routing_action_applied=routing_action,
            variable_resolutions=variables,
        )

        bundle.final_system_prompt = prompt.system_prompt
        bundle.final_user_prompt = prompt.user_prompt

        return bundle

    @staticmethod
    def _estimate_tokens(bundle: ContextBundle) -> int:
        """Rough token count: chars / 4 (standard approximation)."""
        total_chars = (
            len(bundle.final_system_prompt)
            + len(bundle.final_user_prompt)
        )
        return total_chars // 4
