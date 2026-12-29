"""Migrations and row-level security against a real Postgres.

Runs only when PG_TEST_URL points at a throwaway Postgres server (superuser):
    PG_TEST_URL=postgresql://postgres@localhost:5432 pytest server/tests/test_postgres_migrations.py
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import text

from server.db.base import make_engine

PG = os.environ.get("PG_TEST_URL")
pytestmark = pytest.mark.skipif(not PG, reason="PG_TEST_URL not set (Postgres-only test)")
ROOT = Path(__file__).resolve().parents[2]
LIVE_REVISION = "d4e5f6a7b8c9"  # what Supabase runs; schema saved in fixtures/
APP_PW = "ci_only_password"


def _alembic(url, *args):
    return subprocess.run([sys.executable, "-m", "alembic", *args], cwd=ROOT, text=True,
                          capture_output=True, env={**os.environ, "DATABASE_URL": url})


def _new_db(name):
    admin = make_engine(f"{PG}/postgres").execution_options(isolation_level="AUTOCOMMIT")
    with admin.connect() as c:
        c.execute(text(f"DROP DATABASE IF EXISTS {name} WITH (FORCE)"))
        c.execute(text(f"CREATE DATABASE {name}"))
        c.execute(text("DO $$ BEGIN CREATE ROLE immunosense_app NOLOGIN; "
                       "EXCEPTION WHEN duplicate_object THEN NULL; END $$"))
    admin.dispose()
    return f"{PG}/{name}"


@pytest.fixture(scope="module")
def fresh_url():
    url = _new_db("ci_fresh")
    r = _alembic(url, "upgrade", "head")
    assert r.returncode == 0, r.stderr[-1500:]
    return url


def test_upgrade_from_the_live_schema():
    """A changed model without a migration passes on a new database but breaks the live one."""
    url = _new_db("ci_live")
    sql = (ROOT / f"server/tests/fixtures/schema_{LIVE_REVISION}.sql").read_text()
    engine = make_engine(url)
    raw = engine.raw_connection()
    raw.cursor().execute(sql)
    raw.commit()
    raw.close()
    engine.dispose()
    assert _alembic(url, "stamp", LIVE_REVISION).returncode == 0
    r = _alembic(url, "upgrade", "head")
    assert r.returncode == 0, r.stderr[-1500:]
    r = _alembic(url, "check")
    assert r.returncode == 0, "Models changed without a migration:\n" + r.stdout + r.stderr[-1500:]


def test_encryption_refuses_to_start_until_the_database_is_ready():
    """Runs on the live schema, upgraded by the test above."""
    url = f"{PG}/ci_live"
    code = ("from server.db.base import make_engine\nfrom server.db import models\n"
            "from server.db.encryption_check import check_room_for_encrypted_text as c\n"
            f"c(make_engine({url!r}))")
    run = lambda: subprocess.run([sys.executable, "-c", code], cwd=ROOT, text=True, capture_output=True,  # noqa: E731
                                 env={**os.environ, "DATABASE_URL": url})
    assert run().returncode == 0
    with make_engine(url).begin() as c:
        c.execute(text("ALTER TABLE health.symptom_logs ALTER COLUMN free_text TYPE varchar(2000)"))
    r = run()
    assert r.returncode != 0 and "symptom_logs.free_text" in r.stderr and "Update database" in r.stderr


def test_every_personal_table_has_row_level_security(fresh_url):
    with make_engine(fresh_url).connect() as c:
        missing = c.execute(text("""
            SELECT n.nspname || '.' || t.relname FROM pg_class t
            JOIN pg_namespace n ON n.oid = t.relnamespace
            JOIN pg_attribute a ON a.attrelid = t.oid AND a.attname = 'user_id'
            WHERE t.relkind = 'r' AND n.nspname IN ('identity', 'health', 'reference', 'audit')
              AND NOT (t.relrowsecurity AND t.relforcerowsecurity
                       AND EXISTS (SELECT 1 FROM pg_policy p WHERE p.polrelid = t.oid))
        """)).scalars().all()
    assert missing == []


def test_api_scores_as_the_restricted_role_and_keeps_users_apart(fresh_url):
    with make_engine(fresh_url).begin() as c:
        c.execute(text(f"ALTER ROLE immunosense_app LOGIN PASSWORD '{APP_PW}'"))
    host = fresh_url.split("@", 1)[1]
    r = subprocess.run(
        [sys.executable, "-m", "server.tests.pg_api_check"], cwd=ROOT, text=True,
        capture_output=True, env={
            **os.environ, "DATABASE_URL": fresh_url, "DEV_AUTH": "1",
            "IMMUNOSENSE_PHI_KEY": "k" * 40,  # with encryption on, as in production
            "APP_DATABASE_URL": f"postgresql://immunosense_app:{APP_PW}@{host}"})
    assert r.returncode == 0, r.stdout + r.stderr[-1500:]
