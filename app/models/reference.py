"""Reference / configuration tables that drive prompt construction and routing."""
import uuid
from datetime import datetime
from typing import TYPE_CHECKING

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, Column, ForeignKey, Integer, String, Text
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP, UUID
from sqlalchemy.orm import Mapped, relationship
from sqlalchemy.sql import func

from app.models.base import Base

if TYPE_CHECKING:
    from app.models.core import WorkflowRun
    from app.models.knowledge import KnowledgeDocument


class GoalType(Base):
    """Taxonomy of learning goal categories.

    Embeddings on (label + description) enable CAG semantic matching:
    'I want to switch to data science' → career_change.
    """

    __tablename__ = "goal_types"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    code = Column(String(64), unique=True, nullable=False)
    label = Column(String(128), nullable=False)
    description = Column(Text, nullable=False)
    difficulty = Column(String(32), nullable=False)  # beginner | intermediate | advanced
    embedding = Column(Vector(1536), nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)

    # Relationships
    prompt_templates: Mapped[list["PromptTemplate"]] = relationship(
        "PromptTemplate", back_populates="goal_type", lazy="selectin"
    )
    knowledge_documents: Mapped[list["KnowledgeDocument"]] = relationship(
        "KnowledgeDocument", back_populates="goal_type", lazy="selectin"
    )
    workflow_runs: Mapped[list["WorkflowRun"]] = relationship(
        "WorkflowRun", back_populates="resolved_goal_type", lazy="selectin"
    )

    def __repr__(self) -> str:
        return f"<GoalType code={self.code!r} difficulty={self.difficulty!r}>"


class ToneProfile(Base):
    """Communication style definitions injected into prompts.

    Embeddings enable semantic resolution:
    'be motivating and supportive' → encouraging.
    """

    __tablename__ = "tone_profiles"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    code = Column(String(64), unique=True, nullable=False)
    label = Column(String(128), nullable=False)
    system_prefix = Column(Text, nullable=False)   # injected into system prompt
    example_style = Column(Text, nullable=True)    # descriptive example text
    embedding = Column(Vector(1536), nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)

    workflow_runs: Mapped[list["WorkflowRun"]] = relationship(
        "WorkflowRun", back_populates="resolved_tone", lazy="selectin"
    )

    def __repr__(self) -> str:
        return f"<ToneProfile code={self.code!r}>"


class ContentConstraint(Base):
    """Learnable constraint types that modify generation behavior.

    prompt_modifier is appended verbatim to the prompt when this constraint is active.
    """

    __tablename__ = "content_constraints"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    code = Column(String(64), unique=True, nullable=False)
    label = Column(String(128), nullable=False)
    description = Column(Text, nullable=False)
    prompt_modifier = Column(Text, nullable=False)  # injected when constraint is active
    embedding = Column(Vector(1536), nullable=True)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)

    def __repr__(self) -> str:
        return f"<ContentConstraint code={self.code!r}>"


class PromptTemplate(Base):
    """Database-driven prompt templates.

    All prompt strings live here — zero hardcoded prompts in application code.
    required_vars enforces that every {variable} is resolved before the LLM call.
    """

    __tablename__ = "prompt_templates"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    code = Column(String(64), unique=True, nullable=False)
    name = Column(String(128), nullable=False)
    goal_type_id = Column(UUID(as_uuid=True), ForeignKey("goal_types.id"), nullable=True)
    description = Column(Text, nullable=True)
    system_prompt = Column(Text, nullable=False)
    user_template = Column(Text, nullable=False)
    required_vars = Column(JSONB, nullable=False, default=list)
    version = Column(Integer, nullable=False, default=1)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(
        TIMESTAMP(timezone=True),
        server_default=func.now(),
        onupdate=func.now(),
        nullable=False,
    )

    goal_type: Mapped["GoalType | None"] = relationship("GoalType", back_populates="prompt_templates")
    workflow_runs: Mapped[list["WorkflowRun"]] = relationship(
        "WorkflowRun", back_populates="resolved_template", lazy="selectin"
    )

    def __repr__(self) -> str:
        return f"<PromptTemplate code={self.code!r} version={self.version}>"


class RoutingRule(Base):
    """Data-driven conditional routing rules.

    Evaluated by the PromptConstructionStep to override template selection.

    Example:
        condition_field='goal_type.difficulty', condition_op='eq',
        condition_value='advanced', action='use_template:advanced_path_template'
    """

    __tablename__ = "routing_rules"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    code = Column(String(64), unique=True, nullable=False)
    condition_field = Column(String(128), nullable=False)
    condition_op = Column(String(16), nullable=False)   # eq | lt | gte | in | neq
    condition_value = Column(String(256), nullable=False)
    action = Column(String(128), nullable=False)        # use_template:<code> | fallback:<code>
    priority = Column(Integer, nullable=False, default=0)
    is_active = Column(Boolean, default=True, nullable=False)
    created_at = Column(TIMESTAMP(timezone=True), server_default=func.now(), nullable=False)

    def __repr__(self) -> str:
        return f"<RoutingRule code={self.code!r} priority={self.priority}>"
