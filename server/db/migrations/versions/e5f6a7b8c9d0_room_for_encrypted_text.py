"""make room for encrypted text

Revision ID: e5f6a7b8c9d0
Revises: d4e5f6a7b8c9
Create Date: 2026-12-28

Encrypted text is longer than what was typed, so these columns become unlimited
text. Nothing already saved changes, and the code that is live keeps working.
"""
import sqlalchemy as sa
from alembic import op

revision = "e5f6a7b8c9d0"
down_revision = "d4e5f6a7b8c9"
branch_labels = None
depends_on = None

COLUMNS = [
    ("identity", "profiles", "date_of_birth"),
    ("health", "bucket_reports", "explanation"),
    ("health", "symptom_logs", "free_text"),
    ("health", "dietary_logs", "description"),
    ("health", "photos", "user_description"),
]


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return  # SQLite does not limit text length
    for schema, table, column in COLUMNS:
        op.alter_column(table, column, type_=sa.Text(), schema=schema)


def downgrade() -> None:
    """Not shortened again: that could cut off text people have written."""
