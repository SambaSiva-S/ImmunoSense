"""Helpers for migrations.

The first migration builds every table from today's models, so on a new database
later "add column" steps find the column already there. Use these helpers so the
same migrations work on both new and existing databases.
"""

import sqlalchemy as sa
from alembic import op


def add_column_if_missing(table: str, column: sa.Column, schema=None) -> None:
    existing = {c["name"] for c in sa.inspect(op.get_bind()).get_columns(table, schema=schema)}
    if column.name not in existing:
        op.add_column(table, column, schema=schema)
