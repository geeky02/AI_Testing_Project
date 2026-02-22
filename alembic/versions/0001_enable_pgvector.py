"""Enable pgvector extension.

Revision ID: 0001
Revises:
Create Date: 2026-02-19 00:00:01
"""
from typing import Sequence, Union

from alembic import op

revision: str = "0001"
down_revision: Union[str, None] = None
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector")
    op.execute('CREATE EXTENSION IF NOT EXISTS "uuid-ossp"')


def downgrade() -> None:
    # Only drop vector if no vector columns exist; safe in dev/test only
    op.execute("DROP EXTENSION IF EXISTS vector CASCADE")
