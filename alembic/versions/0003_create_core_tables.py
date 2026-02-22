"""Create core runtime tables: submissions, workflow_runs,
knowledge_documents, semantic_cache.

Revision ID: 0003
Revises: 0002
Create Date: 2026-02-19 00:00:03
"""
from typing import Sequence, Union

import sqlalchemy as sa
from alembic import op
from pgvector.sqlalchemy import Vector
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP, UUID

revision: str = "0003"
down_revision: Union[str, None] = "0002"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ── submissions ───────────────────────────────────────────────────────────
    op.create_table(
        "submissions",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("user_text", sa.Text, nullable=False),
        sa.Column("goal_type", sa.Text, nullable=True),
        sa.Column("constraints", JSONB, nullable=False, server_default="'[]'"),
        sa.Column("tone", sa.Text, nullable=True),
        sa.Column("metadata", JSONB, nullable=False, server_default="'{}'"),
        sa.Column("ip_hash", sa.Text, nullable=True),
        sa.Column("status", sa.Text, nullable=False, server_default="'pending'"),
        sa.Column("created_at", TIMESTAMP(timezone=True), server_default=sa.text("now()"), nullable=False),
    )

    # ── workflow_runs ─────────────────────────────────────────────────────────
    op.create_table(
        "workflow_runs",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("submission_id", UUID(as_uuid=True), sa.ForeignKey("submissions.id"), nullable=False),
        sa.Column("status", sa.Text, nullable=False, server_default="'running'"),
        sa.Column("current_step", sa.Text, nullable=True),
        sa.Column("steps_completed", JSONB, nullable=False, server_default="'[]'"),
        sa.Column("resolved_goal_type_id", UUID(as_uuid=True), sa.ForeignKey("goal_types.id"), nullable=True),
        sa.Column("resolved_tone_id", UUID(as_uuid=True), sa.ForeignKey("tone_profiles.id"), nullable=True),
        sa.Column("resolved_template_id", UUID(as_uuid=True), sa.ForeignKey("prompt_templates.id"), nullable=True),
        sa.Column("cag_confidence", sa.Float, nullable=True),
        sa.Column("cag_matched_constraints", JSONB, nullable=False, server_default="'[]'"),
        sa.Column("rag_retrieved_doc_ids", JSONB, nullable=False, server_default="'[]'"),
        sa.Column("final_prompt_hash", sa.Text, nullable=True),
        sa.Column("llm_response", sa.Text, nullable=True),
        sa.Column("tokens_used", sa.Integer, nullable=True),
        sa.Column("latency_ms", sa.Integer, nullable=True),
        sa.Column("error_message", sa.Text, nullable=True),
        sa.Column("started_at", TIMESTAMP(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("completed_at", TIMESTAMP(timezone=True), nullable=True),
    )

    # ── knowledge_documents ───────────────────────────────────────────────────
    op.create_table(
        "knowledge_documents",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("title", sa.Text, nullable=False),
        sa.Column("source_url", sa.Text, nullable=True),
        sa.Column("content", sa.Text, nullable=False),
        sa.Column("chunk_index", sa.Integer, nullable=False, server_default="0"),
        sa.Column("goal_type_id", UUID(as_uuid=True), sa.ForeignKey("goal_types.id"), nullable=True),
        sa.Column("tags", JSONB, nullable=False, server_default="'[]'"),
        sa.Column("embedding", Vector(1536), nullable=False),
        sa.Column("token_count", sa.Integer, nullable=True),
        sa.Column("is_active", sa.Boolean, nullable=False, server_default="true"),
        sa.Column("created_at", TIMESTAMP(timezone=True), server_default=sa.text("now()"), nullable=False),
    )

    # ── semantic_cache ────────────────────────────────────────────────────────
    op.create_table(
        "semantic_cache",
        sa.Column("id", UUID(as_uuid=True), primary_key=True, server_default=sa.text("gen_random_uuid()")),
        sa.Column("input_hash", sa.Text, unique=True, nullable=False),
        sa.Column("input_embedding", Vector(1536), nullable=False),
        sa.Column("matched_goal_type_id", UUID(as_uuid=True), sa.ForeignKey("goal_types.id"), nullable=True),
        sa.Column("matched_tone_id", UUID(as_uuid=True), sa.ForeignKey("tone_profiles.id"), nullable=True),
        sa.Column("matched_constraint_ids", JSONB, nullable=False, server_default="'[]'"),
        sa.Column("confidence", sa.Float, nullable=False),
        sa.Column("hit_count", sa.Integer, nullable=False, server_default="1"),
        sa.Column("created_at", TIMESTAMP(timezone=True), server_default=sa.text("now()"), nullable=False),
        sa.Column("last_hit_at", TIMESTAMP(timezone=True), server_default=sa.text("now()"), nullable=False),
    )


def downgrade() -> None:
    op.drop_table("semantic_cache")
    op.drop_table("knowledge_documents")
    op.drop_table("workflow_runs")
    op.drop_table("submissions")
