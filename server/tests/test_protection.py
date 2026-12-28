"""Encryption, safe settings, limits, and nothing personal in the logs."""

import logging
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from server.api.app import create_app
from server.api.config import Settings
from server.db import crypto
from server.db.base import Base

KEY, NEW_KEY = "k" * 40, "n" * 40
WORDS = "zebra knees hurt after lunch"
ME = {"X-Dev-User": "person-1"}


@pytest.fixture
def session_factory():
    """One in-memory database shared by every thread the test client uses."""
    engine = create_engine("sqlite://", poolclass=StaticPool, hide_parameters=True,
                           connect_args={"check_same_thread": False})
    Base.metadata.create_all(engine)
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)


@pytest.fixture
def key(monkeypatch):
    monkeypatch.setenv("IMMUNOSENSE_PHI_KEY", KEY)


def _client(session_factory, **kw):
    return TestClient(create_app(session_factory, Settings(dev_auth=True, **kw)), raise_server_exceptions=False)


def _whole_database(session_factory):
    with session_factory() as s:
        tables = s.execute(text("SELECT name FROM sqlite_master WHERE type='table'")).scalars().all()
        return "\n".join(str(tuple(r)) for t in tables for r in s.execute(text(f'SELECT * FROM "{t}"')))


# ---------------------------------------------------------------- encryption

def test_words_never_reach_the_database_in_the_clear(session_factory, key):
    c = _client(session_factory)
    assert c.get("/health").json()["text_encryption"] == "on"
    assert c.post("/v1/log/symptom", json={"joint_pain": 6, "free_text": WORDS}, headers=ME).status_code == 200
    assert c.post("/v1/log/meal", json={"description": WORDS}, headers=ME).status_code == 200
    assert c.put("/v1/me/profile", json={"date_of_birth": "1987-03-04"}, headers=ME).status_code == 200
    assert c.post("/v1/evaluate", headers=ME).status_code == 200  # copies the day's log into events
    stored = _whole_database(session_factory)
    assert crypto.PREFIX in stored
    for secret in ("zebra", "1987-03-04"):
        assert secret not in stored


def test_same_words_look_different_each_time(key):
    a, b = crypto.encrypt(WORDS), crypto.encrypt(WORDS)
    assert a != b and crypto.decrypt(a) == crypto.decrypt(b) == WORDS


@pytest.mark.parametrize("words", ["", "మోకాళ్ళ నొప్పి 😀", "x" * 2000])
def test_round_trip(key, words):
    assert crypto.decrypt(crypto.encrypt(words)) == words


def test_text_from_before_encryption_is_still_readable(key):
    assert crypto.decrypt(WORDS) == WORDS


def test_changing_the_key(monkeypatch, key):
    old = crypto.encrypt(WORDS)
    monkeypatch.setenv("IMMUNOSENSE_PHI_KEY", NEW_KEY)
    with pytest.raises(crypto.EncryptionError) as e:
        crypto.decrypt(old)
    assert WORDS not in str(e.value) and NEW_KEY not in str(e.value)
    monkeypatch.setenv("IMMUNOSENSE_PHI_KEY_OLD", KEY)
    assert crypto.decrypt(old) == WORDS


def test_changed_text_is_noticed(key):
    stored = crypto.encrypt(WORDS)
    with pytest.raises(crypto.EncryptionError):
        crypto.decrypt(stored[:-6] + "AAAA==")


def test_weak_or_missing_key(monkeypatch, session_factory):
    monkeypatch.setenv("IMMUNOSENSE_PHI_KEY", "short")
    with pytest.raises(crypto.EncryptionError):
        create_app(session_factory, Settings(dev_auth=True))
    monkeypatch.setenv("IMMUNOSENSE_PHI_KEY", KEY)
    stored = crypto.encrypt(WORDS)
    monkeypatch.delenv("IMMUNOSENSE_PHI_KEY")
    with pytest.raises(crypto.EncryptionError):
        crypto.decrypt(stored)


# ---------------------------------------------------------------- settings

SAFE = dict(production=True, dev_auth=False, enable_debug_endpoint=False, supabase_jwks_url="https://x/jwks",
            cors_origins="https://a.b", app_database_url="postgresql://immunosense_app.ref:pw@h:5432/postgres")


def test_test_login_is_off_unless_asked_for():
    out = subprocess.run([sys.executable, "-c", "from server.api.config import Settings; print(Settings().dev_auth)"],
                         capture_output=True, text=True, env={}, cwd=Path(__file__).resolve().parents[2])
    assert out.stdout.strip() == "False", out.stderr


def test_safe_settings_start(session_factory):
    c = TestClient(create_app(session_factory, Settings(**SAFE)))
    assert c.get("/health").status_code == 200
    assert c.get("/v1/me", headers=ME).status_code == 401
    assert c.get("/docs").status_code == c.get("/openapi.json").status_code == 404


@pytest.mark.parametrize("change", [
    {"dev_auth": True}, {"enable_debug_endpoint": True}, {"supabase_jwks_url": None}, {"cors_origins": "*"},
    {"app_database_url": ""}, {"app_database_url": "postgresql://postgres.ref:hunter2@h/postgres"}])
def test_unsafe_settings_do_not_start(session_factory, change):
    with pytest.raises(RuntimeError) as e:
        create_app(session_factory, Settings(**{**SAFE, **change}))
    assert "hunter2" not in str(e.value)


def test_secrets_are_not_printed():
    s = Settings(database_url="postgresql://a:hunter2@h/d", app_database_url="postgresql://b:hunter2@h/d",
                 supabase_service_role_key="hunter2")
    assert "hunter2" not in repr(s)


# ---------------------------------------------------------------- limits

@pytest.mark.parametrize("path,body", [
    ("/v1/log/symptom", {"free_text": "x" * 2001}), ("/v1/log/meal", {"description": "x" * 2001}),
    ("/v1/log/meal", {"description": "a", "photo_id": "not-an-id"}), ("/v1/photo", {"content_type": "text/html"})])
def test_bad_input_is_refused(session_factory, path, body):
    assert _client(session_factory).post(path, json=body, headers=ME).status_code == 422


def test_huge_request_is_refused_even_without_a_length(session_factory):
    c = _client(session_factory)
    assert c.post("/v1/log/meal", content=b"x" * 70_000, headers=ME).status_code == 413
    assert c.post("/v1/log/meal", content=(b"x" * 10_000 for _ in range(9)), headers=ME).status_code == 413


def test_bad_photo_id_is_not_a_crash(session_factory):
    assert _client(session_factory).get("/v1/photo/nope", headers=ME).status_code == 422


def test_one_busy_person_does_not_block_others(session_factory):
    c = TestClient(create_app(session_factory, Settings(**SAFE, rate_limit_requests=2)))
    codes = [c.get("/v1/me", headers={"CF-Connecting-IP": "1.1.1.1"}).status_code for _ in range(3)]
    assert codes == [401, 401, 429]
    assert c.get("/v1/me", headers={"CF-Connecting-IP": "2.2.2.2"}).status_code == 401


def test_login_without_an_end_date_is_refused(monkeypatch):
    from server.tests.test_auth_tokens import KEY as SIGNING, SETTINGS, _Client
    import jwt
    from fastapi import HTTPException
    from server.api import auth
    monkeypatch.setattr(auth, "_jwks_client", lambda url: _Client())
    forever = jwt.encode({"sub": "u1", "aud": SETTINGS.supabase_jwt_audience, "iat": time.time()}, SIGNING, algorithm="ES256")
    with pytest.raises(HTTPException) as e:
        auth._verify_supabase_jwt(forever, SETTINGS)
    assert e.value.status_code == 401


# ---------------------------------------------------------------- logs

def test_logs_hold_nothing_personal(session_factory, caplog):
    logging.getLogger("immunosense.api").propagate = True
    c = _client(session_factory)
    with caplog.at_level(logging.INFO):
        assert c.post("/v1/log/symptom", json={"joint_pain": 9, "free_text": WORDS}, headers=ME).status_code == 200
        assert c.post("/v1/evaluate", headers=ME).status_code == 200
        with session_factory() as s:
            s.execute(text("DROP TABLE dietary_logs"))
            s.commit()
        r = c.post("/v1/log/meal", json={"description": WORDS}, headers=ME)
    assert r.status_code == 500 and "zebra" not in r.text
    ours = "\n".join(x.getMessage() for x in caplog.records if x.name == "immunosense.api")
    assert "UNHANDLED" in ours and "evaluated" in ours
    for secret in ("zebra", "person-1", "prob="):
        assert secret not in ours


def test_strange_trace_id_is_replaced(session_factory):
    c = _client(session_factory)
    assert c.get("/health", headers={"X-Trace-Id": "x" * 500}).headers["X-Trace-Id"] != "x" * 500
    assert c.get("/health", headers={"X-Trace-Id": "abc-1"}).headers["X-Trace-Id"] == "abc-1"


# ---------------------------------------------------------------- code

def test_no_passwords_or_keys_in_the_code():
    root = Path(__file__).resolve().parents[2]
    files = subprocess.run(["git", "ls-files"], cwd=root, capture_output=True, text=True).stdout.splitlines()
    url = re.compile(r"postgres(?:ql)?(?:\+\w+)?://[^\s:/@]+:([^\s@]+)@(?!localhost|127\.|h[:/])[\w.\[\]-]+")
    keys = re.compile(r"sb_secret_[\w-]{10,}|hf_[A-Za-z0-9]{25,}|gh[pousr]_[A-Za-z0-9]{30,}|sk-ant-[\w-]{20,}|AIza[\w-]{30,}"
                      r"|eyJ[\w-]{10,}\.eyJ[\w-]{20,}\.[\w-]{10,}|api\.render\.com/deploy/\S+key=\w")
    placeholder = re.compile(r"[\[<{$*]|(?i:your|password|example)")
    found = []
    for name in files:
        try:
            lines = (root / name).read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        for n, line in enumerate(lines, 1):
            m = url.search(line)
            if keys.search(line) or (m and not placeholder.search(m[1])):
                found.append(f"{name}:{n}")  # where, never what
    assert found == []
