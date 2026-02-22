"""Cache-Augmented Generation (CAG) semantic matching service.

Resolves free-text user input against reference table rows using pgvector
cosine similarity, building a structured CAGContext that drives all downstream
prompt construction and routing decisions.
"""
import uuid
from statistics import mean

from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import settings
from app.core.errors import CAGMatchError
from app.core.log import get_logger
from app.repositories.constraint_repo import ContentConstraintRepository
from app.repositories.goal_type_repo import GoalTypeRepository
from app.repositories.semantic_cache_repo import SemanticCacheRepository
from app.repositories.tone_profile_repo import ToneProfileRepository
from app.schemas.internal import CAGContext
from app.services.embedding_service import EmbeddingService

logger = get_logger(__name__)


class CAGService:
    """Semantic matcher: user_text → (goal_type, tone, constraints).

    Algorithm:
    1. Embed user_text via OpenAI
    2. Check semantic_cache (cosine similarity > CAG_CACHE_SIMILARITY_THRESHOLD)
    3. On cache miss: pgvector cosine search on goal_types + tone_profiles + content_constraints
    4. Calculate aggregate confidence score
    5. If confidence < CAG_CONFIDENCE_THRESHOLD → set use_fallback = True
    6. Store result in semantic_cache
    """

    def __init__(
        self,
        session: AsyncSession,
        embedding_service: EmbeddingService,
    ) -> None:
        self._goal_type_repo = GoalTypeRepository(session)
        self._tone_repo = ToneProfileRepository(session)
        self._constraint_repo = ContentConstraintRepository(session)
        self._cache_repo = SemanticCacheRepository(session)
        self._embedding_service = embedding_service

    async def match(
        self,
        user_text: str,
        user_embedding: list[float],
        explicit_goal_type: str | None = None,
        explicit_tone: str | None = None,
        explicit_constraints: list[str] | None = None,
    ) -> CAGContext:
        """Resolve user input to a structured CAGContext."""

        # ── 1. Check semantic cache ───────────────────────────────────────────
        cache_hit = await self._cache_repo.find_similar(
            query_embedding=user_embedding,
            min_similarity=settings.CAG_CACHE_SIMILARITY_THRESHOLD,
        )
        if cache_hit is not None:
            logger.info("cag_cache_hit", confidence=cache_hit.confidence)
            return await self._build_context_from_cache(cache_hit, explicit_constraints)

        # ── 2. Resolve goal_type ──────────────────────────────────────────────
        if explicit_goal_type:
            goal_type = await self._goal_type_repo.get_by_code(explicit_goal_type)
            if goal_type is None:
                raise CAGMatchError(f"Unknown goal_type code: {explicit_goal_type!r}")
            goal_similarity = 1.0
        else:
            results = await self._goal_type_repo.find_similar(user_embedding, top_k=3)
            if not results:
                raise CAGMatchError("No goal_types found in database")
            goal_type, goal_similarity = results[0]

        logger.info(
            "cag_goal_type_resolved",
            code=goal_type.code,
            similarity=round(goal_similarity, 4),
        )

        # ── 3. Resolve tone ───────────────────────────────────────────────────
        if explicit_tone:
            tone = await self._tone_repo.get_by_code(explicit_tone)
            if tone is None:
                raise CAGMatchError(f"Unknown tone code: {explicit_tone!r}")
            tone_similarity = 1.0
        else:
            tone_results = await self._tone_repo.find_similar(user_embedding, top_k=1)
            if not tone_results:
                raise CAGMatchError("No tone_profiles found in database")
            tone, tone_similarity = tone_results[0]

        logger.info(
            "cag_tone_resolved",
            code=tone.code,
            similarity=round(tone_similarity, 4),
        )

        # ── 4. Resolve constraints ────────────────────────────────────────────
        if explicit_constraints:
            # Use explicit codes — no semantic inference needed
            constraints = await self._constraint_repo.get_by_codes(explicit_constraints)
            constraint_similarities = [1.0] * len(constraints)
        else:
            # Semantic inference from free text
            constraint_results = await self._constraint_repo.find_similar(
                user_embedding, top_k=5, min_similarity=0.65
            )
            constraints = [c for c, _ in constraint_results]
            constraint_similarities = [s for _, s in constraint_results]

        logger.info(
            "cag_constraints_resolved",
            codes=[c.code for c in constraints],
        )

        # ── 5. Calculate confidence ───────────────────────────────────────────
        all_similarities = [goal_similarity, tone_similarity] + constraint_similarities
        confidence = mean(all_similarities) if all_similarities else 0.0
        use_fallback = confidence < settings.CAG_CONFIDENCE_THRESHOLD

        if use_fallback:
            logger.warning(
                "cag_low_confidence_fallback",
                confidence=round(confidence, 4),
                threshold=settings.CAG_CONFIDENCE_THRESHOLD,
            )

        ctx = CAGContext(
            goal_type_id=goal_type.id,
            goal_type_code=goal_type.code,
            goal_type_label=goal_type.label,
            goal_type_difficulty=goal_type.difficulty,
            tone_id=tone.id,
            tone_code=tone.code,
            tone_system_prefix=tone.system_prefix,
            tone_example_style=tone.example_style,
            constraint_ids=[c.id for c in constraints],
            constraint_codes=[c.code for c in constraints],
            constraint_prompt_modifiers=[c.prompt_modifier for c in constraints],
            confidence=confidence,
            use_fallback=use_fallback,
            from_cache=False,
        )

        # ── 6. Store in semantic cache ────────────────────────────────────────
        try:
            await self._cache_repo.store(
                input_text=user_text,
                input_embedding=user_embedding,
                cag_context=ctx,
            )
        except Exception as exc:
            # Cache write failure is non-fatal
            logger.warning("cag_cache_write_failed", error=str(exc))

        return ctx

    async def _build_context_from_cache(
        self,
        cache_entry: object,
        explicit_constraints: list[str] | None,
    ) -> CAGContext:
        """Reconstruct CAGContext from a semantic cache entry."""
        entry = cache_entry  # type: ignore[assignment]

        # Load the referenced rows to get full data
        goal_type = await self._goal_type_repo.get_by_id(entry.matched_goal_type_id)
        tone = await self._tone_repo.get_by_id(entry.matched_tone_id)

        if goal_type is None or tone is None:
            raise CAGMatchError("Cache entry references deleted reference data")

        # Load constraints
        cached_constraint_ids = [uuid.UUID(cid) for cid in (entry.matched_constraint_ids or [])]

        if explicit_constraints:
            constraints = await self._constraint_repo.get_by_codes(explicit_constraints)
        else:
            constraints = []
            for cid in cached_constraint_ids:
                c = await self._constraint_repo.get_by_id(cid)
                if c:
                    constraints.append(c)

        return CAGContext(
            goal_type_id=goal_type.id,
            goal_type_code=goal_type.code,
            goal_type_label=goal_type.label,
            goal_type_difficulty=goal_type.difficulty,
            tone_id=tone.id,
            tone_code=tone.code,
            tone_system_prefix=tone.system_prefix,
            tone_example_style=tone.example_style,
            constraint_ids=[c.id for c in constraints],
            constraint_codes=[c.code for c in constraints],
            constraint_prompt_modifiers=[c.prompt_modifier for c in constraints],
            confidence=entry.confidence,
            use_fallback=entry.confidence < settings.CAG_CONFIDENCE_THRESHOLD,
            from_cache=True,
        )
