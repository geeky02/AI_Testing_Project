"""Core runtime tables: submissions, workflow runs, and semantic cache."""
import uuid
from typing import TYPE_CHECKING

from pgvector.sqlalchemy import Vector
from sqlalchemy import Column, Float, ForeignKey, Integer, Text
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP, UUID
from sqlalchemy.orm import Mapped, relationship
from sqlalchemy.sql import func

from app.models.base import Base

if TYPE_CHECKING:
    from app.models.reference import GoalType, PromptTemplate, ToneProfile


class Submission(Base):
    """Every incoming generate request is persisted here before workflow execution."""

    __tablename__ = "submissions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_text = Column(Text, nullable=False)
    goal_type = Column(Text, nullable=True)       # from request (may be null → resolved by CAG)
    constraints = Column(JSONB, nullable=False, default=list)
    tone = Column(Text, nullable=True)
    metadata_ = Column("metadata", JSONB, nullable=False, default=dict)
    ip_hash = Column(Text, nullable=True)
    status = Column(Text, nullable=False, default="pending")  # pending | running | completed | failed
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)

    workflow_runs: Mapped[list["WorkflowRun"]] = relationship(
        "WorkflowRun", back_populates="submission", lazy="selectin"
    )

    def __repr__(self) -> str:
        return f"<Submission id={self.id} status={self.status!r}>"


class WorkflowRun(Base):
    """Full audit trail for every workflow execution, step by step."""

    __tablename__ = "workflow_runs"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    submission_id = Column(UUID(as_uuid=True), ForeignKey("submissions.id"), nullable=False)
    status = Column(Text, nullable=False, default="running")  # running | completed | failed | fallback
    current_step = Column(Text, nullable=True)
    steps_completed = Column(JSONB, nullable=False, default=list)

    # Resolved context references
    resolved_goal_type_id = Column(UUID(as_uuid=True), ForeignKey("goal_types.id"), nullable=True)
    resolved_tone_id = Column(UUID(as_uuid=True), ForeignKey("tone_profiles.id"), nullable=True)
    resolved_template_id = Column(UUID(as_uuid=True), ForeignKey("prompt_templates.id"), nullable=True)

    # CAG diagnostics
    cag_confidence = Column(Float, nullable=True)
    cag_matched_constraints = Column(JSONB, nullable=False, default=list)

    # RAG diagnostics
    rag_retrieved_doc_ids = Column(JSONB, nullable=False, default=list)

    # LLM outputs
    final_prompt_hash = Column(Text, nullable=True)  # SHA-256 of assembled prompt (not stored in full)
    llm_response = Column(Text, nullable=True)
    tokens_used = Column(Integer, nullable=True)
    latency_ms = Column(Integer, nullable=True)

    error_message = Column(Text, nullable=True)
    started_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)
    completed_at = Column(TIMESTAMP(timezone=True), nullable=True)

    # Relationships
    submission: Mapped["Submission"] = relationship("Submission", back_populates="workflow_runs")
    resolved_goal_type: Mapped["GoalType | None"] = relationship("GoalType", back_populates="workflow_runs")
    resolved_tone: Mapped["ToneProfile | None"] = relationship("ToneProfile", back_populates="workflow_runs")
    resolved_template: Mapped["PromptTemplate | None"] = relationship(
        "PromptTemplate", back_populates="workflow_runs"
    )

    def __repr__(self) -> str:
        return f"<WorkflowRun id={self.id} status={self.status!r}>"


class SemanticCache(Base):
    """Caches CAG match results keyed by input hash + embedding similarity.

    Hit condition: cosine_similarity(query_embedding, cached_embedding) > threshold.
    Avoids redundant OpenAI embedding calls and pgvector reference-table scans.
    """

    __tablename__ = "semantic_cache"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    input_hash = Column(Text, unique=True, nullable=False)  # SHA-256 of normalized input text
    input_embedding = Column(Vector(1536), nullable=False)

    matched_goal_type_id = Column(UUID(as_uuid=True), ForeignKey("goal_types.id"), nullable=True)
    matched_tone_id = Column(UUID(as_uuid=True), ForeignKey("tone_profiles.id"), nullable=True)
    matched_constraint_ids = Column(JSONB, nullable=False, default=list)

    confidence = Column(Float, nullable=False)
    hit_count = Column(Integer, nullable=False, default=1)
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)
    last_hit_at = Column(
        TIMESTAMP(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False
    )

    def __repr__(self) -> str:
        return f"<SemanticCache hash={self.input_hash[:8]}… confidence={self.confidence:.2f}>"
