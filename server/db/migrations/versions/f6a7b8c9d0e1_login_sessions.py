"""login sessions, for the security layer

Revision ID: f6a7b8c9d0e1
Revises: e5f6a7b8c9d0
Create Date: 2026-12-28

Only adds things, so the code that is live keeps working.
"""
import sqlalchemy as sa
from alembic import op

revision = "f6a7b8c9d0e1"
down_revision = "e5f6a7b8c9d0"
branch_labels = None
depends_on = None

T = '"audit"."login_sessions"'


def upgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    # The first migration builds every table from today's models, so on a new
    # database this one is already there.
    if not sa.inspect(op.get_bind()).has_table("login_sessions", schema="audit"):
        op.create_table(
            "login_sessions",
            sa.Column("session_id", sa.String(64), nullable=False),
            sa.Column("user_id", sa.String(128), nullable=False),
            sa.Column("device", sa.String(60), nullable=False),
            sa.Column("first_seen", sa.DateTime(timezone=True), nullable=False),
            sa.Column("last_seen", sa.DateTime(timezone=True), nullable=False),
            sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
            sa.Column("ended_reason", sa.String(24), nullable=True),
            sa.PrimaryKeyConstraint("session_id", name="pk_login_sessions"),
            schema="audit",
        )
        op.create_index("ix_audit_login_sessions_user_id", "login_sessions", ["user_id"], schema="audit")
    op.execute(f"GRANT SELECT, INSERT, UPDATE, DELETE ON {T} TO immunosense_app")
    op.execute(f"ALTER TABLE {T} ENABLE ROW LEVEL SECURITY")
    op.execute(f"ALTER TABLE {T} FORCE ROW LEVEL SECURITY")
    op.execute(f"""CREATE POLICY login_sessions_isolation ON {T}
        USING (user_id = current_setting('app.current_user_id', true))
        WITH CHECK (user_id = current_setting('app.current_user_id', true))""")
    # The app's login can only see one person's rows at a time. This lets it count
    # security events for everyone, and returns nothing but the counts.
    op.execute("""
        CREATE OR REPLACE FUNCTION audit.security_summary() RETURNS TABLE (kind text, times bigint)
        LANGUAGE sql STABLE SECURITY DEFINER SET search_path = '' AS $$
            SELECT resource::text, count(*) FROM audit.access_log
            WHERE action = 'security' AND occurred_at > now() - interval '1 day' GROUP BY resource $$""")
    op.execute("REVOKE ALL ON FUNCTION audit.security_summary() FROM PUBLIC")
    op.execute("GRANT EXECUTE ON FUNCTION audit.security_summary() TO immunosense_app")


def downgrade() -> None:
    if op.get_bind().dialect.name != "postgresql":
        return
    op.execute("DROP FUNCTION IF EXISTS audit.security_summary()")
    op.drop_table("login_sessions", schema="audit")
