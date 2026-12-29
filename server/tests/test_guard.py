"""The security layer, tested the way an attacker would use it."""

import time

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from server.api import auth, guard
from server.api.app import create_app
from server.api.config import Settings
from server.db.base import Base
from server.tests.test_auth_tokens import _Client, _token

PHONE, LAPTOP = "okhttp/4.12", "Mozilla/5.0 (Windows NT 10.0) AppleWebKit/537.36 Chrome/143.0 Safari/537.36"


@pytest.fixture
def sf():
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


@pytest.fixture
def start(sf, monkeypatch):
    monkeypatch.setattr(auth, "_jwks_client", lambda url: _Client())
    return lambda **kw: TestClient(create_app(sf, Settings(
        dev_auth=False, supabase_jwks_url="https://x/jwks", rate_limit_requests=0, **kw)))


def login(session, person="alice", agent=PHONE, iat=None):
    return {"Authorization": f"Bearer {_token(sub=person, session_id=session, iat=iat or time.time())}", "User-Agent": agent}


def events(sf, kind):
    with sf() as s:
        return s.execute(text("SELECT count(*) FROM access_log WHERE resource = :r"), {"r": f"security.{kind}"}).scalar()


def test_stolen_pass_stops_working_at_sign_out(start):
    api, stolen = start(), login("s1")
    assert api.get("/v1/me", headers=stolen).status_code == 200
    assert api.post("/v1/me/sessions/end", json={"scope": "this"}, headers=stolen).status_code == 200
    r = api.get("/v1/me", headers=stolen)
    assert r.status_code == 401 and r.json()["detail"] == "session_ended"
    # A renewed pass for the same session, and a restarted server, are refused too.
    assert api.get("/v1/me", headers=login("s1", iat=time.time() + 5)).status_code == 401
    assert start().get("/v1/me", headers=stolen).status_code == 401
    assert api.get("/v1/me", headers=login("s2")).status_code == 200  # signing in again works


def test_sign_out_others_keeps_this_one(start):
    api = start()
    for s in ("s1", "s2", "s3"):
        api.get("/v1/me", headers=login(s))
    assert api.post("/v1/me/sessions/end", json={"scope": "others"}, headers=login("s1")).json()["ended"] == 2
    assert [api.get("/v1/me", headers=login(s)).status_code for s in ("s1", "s2", "s3")] == [200, 401, 401]


def test_sign_out_others_reaches_a_session_we_never_saw(start):
    api, hidden = start(), login("thief", iat=time.time() - 60)
    api.post("/v1/me/sessions/end", json={"scope": "others"}, headers=login("s1"))
    assert api.get("/v1/me", headers=hidden).status_code == 401
    assert api.get("/v1/me", headers=login("later", iat=time.time() + 5)).status_code == 200


def test_nobody_can_touch_someone_elses_sessions(start):
    api = start()
    api.get("/v1/me", headers=login("s1", "alice"))
    assert api.post("/v1/me/sessions/end", json={"scope": "others"}, headers=login("m1", "mallory")).json()["ended"] == 0
    assert api.post("/v1/me/sessions/end", json={"scope": "others", "user_id": "alice", "session_id": "s1"},
                    headers=login("m1", "mallory")).json()["ended"] == 0
    assert api.get("/v1/me", headers=login("s1", "alice")).status_code == 200
    assert len(api.get("/v1/me/sessions", headers=login("m1", "mallory")).json()["items"]) == 1
    assert api.get("/v1/me/sessions").status_code == 401


def test_device_list(start):
    api = start()
    api.get("/v1/me", headers=login("s1"))
    items = api.get("/v1/me/sessions", headers=login("s2", agent=LAPTOP)).json()["items"]
    assert {(i["device"], i["this_device"]) for i in items} == {("Android app", False), ("Chrome on Windows", True)}
    assert "s1" not in str(items)  # session ids stay on the server


def test_new_device_is_noted_but_not_blocked(start, sf):
    api = start()
    api.get("/v1/me", headers=login("s1"))
    api.get("/v1/me", headers=login("s2"))  # same kind of device
    assert events(sf, "new_device") == 0
    assert api.get("/v1/me", headers=login("s3", agent=LAPTOP)).status_code == 200
    assert events(sf, "new_device") == 1


def test_busy_session_is_noted_once_and_never_blocked(start, sf, monkeypatch):
    monkeypatch.setattr(guard, "BUSY_READS", 5)
    api = start()
    assert {api.get("/v1/me", headers=login("s1")).status_code for _ in range(20)} == {200}
    assert events(sf, "busy_session") == 1


def test_a_broken_layer_never_locks_people_out(start, sf):
    with sf() as s:
        s.execute(text("DROP TABLE login_sessions"))
        s.commit()
    api = start()
    assert api.get("/v1/me", headers=login("s1")).status_code == 200
    assert api.get("/v1/me", headers={"Authorization": "Bearer junk"}).status_code == 401  # the login still counts


def test_database_is_not_asked_on_every_request(start, monkeypatch):
    asked = []
    real = guard.SessionGuard._look_up
    monkeypatch.setattr(guard.SessionGuard, "_look_up", lambda self, *a: (asked.append(1), real(self, *a)))
    api = start()
    for _ in range(10):
        api.get("/v1/me", headers=login("s1"))
    assert len(asked) == 1


def test_summary_is_hidden_and_holds_only_counts(start):
    key = "c" * 32
    assert start().get("/v1/security/summary", headers={"X-Control-Key": ""}).status_code == 404
    api = start(control_key=key)
    api.get("/v1/me", headers={"Authorization": "Bearer junk"})
    api.get("/v1/me", headers=login("s1"))
    api.get("/v1/me", headers=login("s2", agent=LAPTOP))
    assert api.get("/v1/security/summary").status_code == 404
    assert api.get("/v1/security/summary", headers={"X-Control-Key": "wrong"}).status_code == 404
    assert api.get("/v1/security/summary", headers={"X-Control-Key": key}).json() == {"refused_logins": 1, "new_device": 1}


@pytest.mark.parametrize("agent,name", [
    (PHONE, "Android app"), ("ImmunoSense/1 CFNetwork/1568 Darwin/24", "iPhone app"), (LAPTOP, "Chrome on Windows"),
    ("Mozilla/5.0 (iPhone; CPU iPhone OS 18_1 like Mac OS X) Version/18.1 Safari/604.1", "Safari on iPhone"),
    ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15) Chrome/143 Safari/537 Edg/143", "Edge on Mac"),
    ("Mozilla/5.0 (Linux; Android 16) Chrome/143 Mobile Safari/537", "Chrome on Android"), (None, "Another device"),
    ("<script>alert(1)</script>", "Another device")])
def test_device_names(agent, name):
    assert guard.device_name(agent) == name
