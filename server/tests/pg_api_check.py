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
