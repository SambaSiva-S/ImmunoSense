"""Severe input must move the score, end to end through the API."""

from datetime import datetime, timedelta, timezone

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from server.api.app import create_app
from server.api.config import Settings
from server.db.base import Base
from server.db.models import BiomarkerReading, SymptomLog

H = {"X-Dev-User": "scoring"}
FIELDS = ("fatigue", "joint_pain", "brain_fog_severity", "gi_distress", "sleep_severity")


@pytest.fixture
def env():
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False},
                           poolclass=StaticPool, future=True)
    Base.metadata.create_all(engine)
    sf = sessionmaker(bind=engine, expire_on_commit=False, future=True)
    app = create_app(session_factory=sf, settings=Settings(
        dev_auth=True, enable_debug_endpoint=True, model_dir="", hf_model_repo=""))
    return TestClient(app), sf


def _score(client, sf, level, esr=60, lab_age_days=0, usual=None):
    client.post("/v1/log/symptom", json={f: level for f in FIELDS}, headers=H)
    client.post("/v1/log/biomarker", json={"esr": esr}, headers=H)
    now = datetime.now(timezone.utc)
    with sf() as s:
        uid = s.query(SymptomLog).first().user_id
        s.query(BiomarkerReading).first().measured_at = now - timedelta(days=lab_age_days)
        if usual is not None:
            for i in range(1, 15):
                s.add(SymptomLog(user_id=uid, bucket_id=f"past{i}",
                                 logged_at=now - timedelta(days=i),
                                 **{f: usual for f in FIELDS}))
        s.commit()
    return client.post("/v1/evaluate/debug", headers=H).json()


def test_severe_day_raises_the_score(env):
    assert _score(*env, level=10)["flare_probability"] > 0.15


def test_calm_day_lowers_the_score(env):
    assert _score(*env, level=0, esr=5)["flare_probability"] < 0.08


def test_old_labs_fade_out(env):
    d = _score(*env, level=10, lab_age_days=90)
    assert d["confidence_level"] == "insufficient"


def _symptom_signal(d):
    return next(c["signal_strength"] for c in d["fusion_contributions"]
                if c["agent_id"] == "agent5_symptoms_mood")


def test_past_logs_set_the_personal_baseline(env):
    assert _symptom_signal(_score(*env, level=7.5, usual=7.5)) < 0.5
