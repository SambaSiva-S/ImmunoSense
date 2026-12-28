"""Run by test_postgres_migrations.py in its own process.

conftest.py puts the test process in SQLite mode, where tables have no schema
names, so the Postgres check has to start clean, like the real server.
"""

import os

from fastapi.testclient import TestClient
from sqlalchemy import text

from server.api.app import app
from server.db.base import make_engine

api = TestClient(app)
alice, bob = {"X-Dev-User": "alice"}, {"X-Dev-User": "bob"}
day = {f: 8 for f in ("fatigue", "joint_pain", "brain_fog_severity", "gi_distress",
                      "sleep_severity", "energy_severity")}
r = api.post("/v1/log/symptom", json=day, headers=alice)
assert r.status_code == 200, r.text
r = api.post("/v1/log/biomarker", json={"esr": 80}, headers=alice)
assert r.status_code == 200, r.text
r = api.post("/v1/evaluate", headers=alice)
assert r.status_code == 200 and r.json()["severity_band"], r.text
assert api.get("/v1/report/latest", headers=alice).status_code == 200
assert api.get("/v1/report/latest", headers=bob).status_code == 404

# No user set on the connection: the database itself must return nothing.
with make_engine(os.environ["APP_DATABASE_URL"]).connect() as c:
    assert c.execute(text("SELECT count(*) FROM health.symptom_logs")).scalar() == 0
print("ok")

# The security layer, signed in for real and as the restricted login.
from server.api import auth  # noqa: E402
from server.api.app import create_app  # noqa: E402
from server.api.config import Settings  # noqa: E402
from server.tests.test_auth_tokens import _Client, _token  # noqa: E402

auth._jwks_client = lambda url: _Client()
real = TestClient(create_app(settings=Settings(dev_auth=False, supabase_jwks_url="https://example.invalid/jwks",
                                               control_key="c" * 32)))


def login(person, session, agent="okhttp/4"):
    return {"Authorization": f"Bearer {_token(sub=person, session_id=session, iat=0)}", "User-Agent": agent}


phone, laptop, stranger = login("carol", "s1"), login("carol", "s2", "Chrome Windows"), login("dave", "s3")
for who in (phone, laptop, stranger):
    assert real.get("/v1/me", headers=who).status_code == 200
assert {d["device"] for d in real.get("/v1/me/sessions", headers=phone).json()["items"]} == {"Android app", "Chrome on Windows"}
assert len(real.get("/v1/me/sessions", headers=stranger).json()["items"]) == 1
assert real.post("/v1/me/sessions/end", json={"scope": "others"}, headers=laptop).json()["ended"] == 1
assert real.get("/v1/me", headers=phone).status_code == 401
assert real.get("/v1/me", headers=laptop).status_code == real.get("/v1/me", headers=stranger).status_code == 200
seen = real.get("/v1/security/summary", headers={"X-Control-Key": "c" * 32}).json()
assert seen["new_device"] == 1 and seen["others_signed_out"] == 1, seen
assert "carol" not in str(seen)
