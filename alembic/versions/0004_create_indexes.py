"""Create IVFFlat vector indexes and standard B-tree indexes.

IVFFlat parameters:
  - lists=100 for knowledge_documents (larger dataset expected)
  - lists=50  for semantic_cache and reference tables (smaller datasets)

Note: IVFFlat indexes require data to be present for optimal list calculation.
In production, recreate indexes after seeding with full dataset.

Revision ID: 0004
Revises: 0003
Create Date: 2026-02-19 00:00:04
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0004"
down_revision: Union[str, None] = "0003"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    # ── Vector indexes (IVFFlat cosine) ───────────────────────────────────────
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_knowledge_docs_embedding "
        "ON knowledge_documents USING ivfflat (embedding vector_cosine_ops) "
        "WITH (lists = 100)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_semantic_cache_embedding "
        "ON semantic_cache USING ivfflat (input_embedding vector_cosine_ops) "
        "WITH (lists = 50)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_goal_types_embedding "
        "ON goal_types USING ivfflat (embedding vector_cosine_ops) "
        "WITH (lists = 10)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_tone_profiles_embedding "
        "ON tone_profiles USING ivfflat (embedding vector_cosine_ops) "
        "WITH (lists = 10)"
    )
    op.execute(
        "CREATE INDEX IF NOT EXISTS idx_content_constraints_embedding "
        "ON content_constraints USING ivfflat (embedding vector_cosine_ops) "
        "WITH (lists = 10)"
    )

    # ── Standard indexes ──────────────────────────────────────────────────────
    op.create_index("idx_workflow_runs_submission_id", "workflow_runs", ["submission_id"])
    op.create_index("idx_workflow_runs_status", "workflow_runs", ["status"])
    op.create_index("idx_submissions_status", "submissions", ["status"])
    op.create_index("idx_submissions_created_at", "submissions", ["created_at"])
    op.create_index("idx_knowledge_docs_goal_type_id", "knowledge_documents", ["goal_type_id"])
    op.create_index("idx_knowledge_docs_is_active", "knowledge_documents", ["is_active"])
    op.create_index("idx_semantic_cache_input_hash", "semantic_cache", ["input_hash"])


def downgrade() -> None:
    # Drop vector indexes
    op.execute("DROP INDEX IF EXISTS idx_knowledge_docs_embedding")
    op.execute("DROP INDEX IF EXISTS idx_semantic_cache_embedding")
    op.execute("DROP INDEX IF EXISTS idx_goal_types_embedding")
    op.execute("DROP INDEX IF EXISTS idx_tone_profiles_embedding")
    op.execute("DROP INDEX IF EXISTS idx_content_constraints_embedding")

    # Drop standard indexes
    op.drop_index("idx_workflow_runs_submission_id", "workflow_runs")
    op.drop_index("idx_workflow_runs_status", "workflow_runs")
    op.drop_index("idx_submissions_status", "submissions")
    op.drop_index("idx_submissions_created_at", "submissions")
    op.drop_index("idx_knowledge_docs_goal_type_id", "knowledge_documents")
    op.drop_index("idx_knowledge_docs_is_active", "knowledge_documents")
    op.drop_index("idx_semantic_cache_input_hash", "semantic_cache")
