"""Embed all reference table rows that currently have NULL embeddings.

Usage:
    python -m scripts.reembed_reference_tables

This should be run after every migration that seeds or updates reference data.
It calls OpenAI's embeddings API and stores the vectors in PostgreSQL.
"""
import asyncio
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from openai import AsyncOpenAI
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.core.config import settings
from app.core.log import configure_logging, get_logger
from app.models.reference import ContentConstraint, GoalType, ToneProfile
from app.services.embedding_service import EmbeddingService

logger = get_logger(__name__)


async def reembed_table(
    session: AsyncSession,
    embedding_service: EmbeddingService,
    model_class: type,
    text_fn: callable,  # type: ignore[valid-type]
) -> int:
    """Embed all rows in model_class that have NULL embeddings."""
    from sqlalchemy import select

    stmt = select(model_class).where(model_class.embedding.is_(None))  # type: ignore[attr-defined]
    result = await session.execute(stmt)
    rows = list(result.scalars().all())

    if not rows:
        logger.info("no_rows_to_embed", table=model_class.__tablename__)
        return 0

    texts = [text_fn(row) for row in rows]

    logger.info(
        "embedding_batch",
        table=model_class.__tablename__,
        count=len(texts),
    )

    # Batch in chunks of 100 to respect API limits
    all_embeddings: list[list[float]] = []
    for i in range(0, len(texts), 100):
        batch = texts[i : i + 100]
        embeddings = await embedding_service.embed_batch(batch)
        all_embeddings.extend(embeddings)

    for row, embedding in zip(rows, all_embeddings):
        row.embedding = embedding  # type: ignore[attr-defined]

    await session.commit()
    logger.info("embeddings_stored", table=model_class.__tablename__, count=len(rows))
    return len(rows)


async def main() -> None:
    configure_logging()

    engine = create_async_engine(settings.DATABASE_URL, echo=False)
    SessionFactory = async_sessionmaker(engine, class_=AsyncSession, expire_on_commit=False)
    client = AsyncOpenAI(api_key=settings.OPENAI_API_KEY)
    embedding_service = EmbeddingService(client=client)

    async with SessionFactory() as session:
        total = 0

        total += await reembed_table(
            session,
            embedding_service,
            GoalType,
            lambda r: f"{r.label} — {r.description}",
        )
        total += await reembed_table(
            session,
            embedding_service,
            ToneProfile,
            lambda r: f"{r.label} — {r.system_prefix}",
        )
        total += await reembed_table(
            session,
            embedding_service,
            ContentConstraint,
            lambda r: f"{r.label} — {r.description}",
        )

    logger.info("reembed_complete", total_rows_embedded=total)
    await engine.dispose()


if __name__ == "__main__":
    asyncio.run(main())
