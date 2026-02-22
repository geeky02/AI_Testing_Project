"""Knowledge base documents for RAG retrieval."""
import uuid
from typing import TYPE_CHECKING

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, Column, ForeignKey, Integer, Text
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP, UUID
from sqlalchemy.orm import Mapped, relationship
from sqlalchemy.sql import func

from app.models.base import Base

if TYPE_CHECKING:
    from app.models.reference import GoalType


class KnowledgeDocument(Base):
    """Pre-chunked learning resource with vector embedding.

    Each row is one chunk (~512 tokens). The IVFFlat index on `embedding`
    enables sub-millisecond cosine similarity queries via pgvector.
    """

    __tablename__ = "knowledge_documents"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    title = Column(Text, nullable=False)
    source_url = Column(Text, nullable=True)
    content = Column(Text, nullable=False)           # chunk text
    chunk_index = Column(Integer, nullable=False, default=0)
    goal_type_id = Column(UUID(as_uuid=True), ForeignKey("goal_types.id"), nullable=True)
    tags = Column(JSONB, nullable=False, default=list)
    embedding = Column(Vector(1536), nullable=False)
    token_count = Column(Integer, nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)

    goal_type: Mapped["GoalType | None"] = relationship("GoalType", back_populates="knowledge_documents")

    def __repr__(self) -> str:
        return f"<KnowledgeDocument title={self.title!r} chunk={self.chunk_index}>"
