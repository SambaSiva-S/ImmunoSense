"""AI suggestions: consent first, only what the person said, and nothing saved or logged."""

import json
import logging
from datetime import date
from types import SimpleNamespace as NS

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, func, select
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from server.ai import understand as ai
from server.ai.check_examples import judge
from server.ai.service import AI, MODEL, SPEECH_MODEL, Unavailable
from server.api.app import create_app
from server.api.config import Settings
from server.db.base import Base
from server.db.models import DietaryLog, SymptomLog

ME = {"X-Dev-User": "person-1"}
SAID = "My knuckles are full of glass, really bad. Had the shrimp curry. CRP was 12.4"
TODAY = date(2026, 12, 30)


def answer(**kw):
    return {"help": "none", "symptoms": [], "meals": [], "labs": [], **kw}


def symptom(words, level=None, level_words=None, field="joint_pain", day="today"):
    return {"field": field, "words": words, "level": level, "level_words": level_words, "day": day}


KEY = AI("key")


class FakeAI:
    """Stands in for Hugging Face. Remembers what it was sent."""

    def __init__(self, monkeypatch, reply, stop="stop", status=200):
        self.reply, self.stop, self.status, self.asked = reply, stop, status, []
        monkeypatch.setattr("server.ai.service.httpx.post", self.post)

    def post(self, url, **kw):
        self.asked.append((url, kw))
        if isinstance(self.reply, Exception):
            raise self.reply
        if url.endswith("/audio/transcriptions"):
            body = {"text": self.reply}
        else:
            body = {"choices": [{"finish_reason": self.stop, "message": {"content": json.dumps(self.reply)}}]}
        return NS(status_code=self.status, json=lambda: body, text=SAID)

    def sent(self):
        return json.loads(self.asked[0][1]["json"]["messages"][1]["content"])


# ------------------------------------------------------------ only what was said

def test_keeps_what_the_person_said():
    got = ai.keep_what_was_said(answer(
        symptoms=[symptom("knuckles are full of glass", 4, "really bad")],
        meals=[{"description": "Shrimp curry", "words": "shrimp curry", "blamed": False, "day": "today"}],
        labs=[{"test": "crp", "value": 12.4, "words": "CRP was 12.4", "date": "2026-12-28"}]), SAID, TODAY)
    assert got["symptoms"] == [{"field": "joint_pain", "label": "Joint pain", "words": "knuckles are full of glass", "level": 4, "day": "today"}]
    assert got["meals"][0]["description"] == "Shrimp curry"
    assert got["labs"][0]["date"] == "2026-12-28"


@pytest.mark.parametrize("words", ["my hips ache", "", "   "])
def test_drops_words_nobody_said(words):
    assert ai.keep_what_was_said(answer(symptoms=[symptom(words, 5, "really bad")]), SAID, TODAY)["symptoms"] == []


@pytest.mark.parametrize("level_words", [None, "", "unbearable"])
def test_never_guesses_a_strength(level_words):
    got = ai.keep_what_was_said(answer(symptoms=[symptom("full of glass", 5, level_words)]), SAID, TODAY)
    assert got["symptoms"][0]["level"] is None


@pytest.mark.parametrize("value,words", [(124, "CRP was 12.4"), (12, "CRP was 12.4"), (12.4, "CRP was high"), (900, "CRP was 900")])
def test_drops_lab_values_nobody_said(value, words):
    said = SAID + " CRP was high CRP was 900"
    assert ai.keep_what_was_said(answer(labs=[{"test": "crp", "value": value, "words": words, "date": None}]), said, TODAY)["labs"] == []


@pytest.mark.parametrize("when", ["2026-12-31", "2019-01-01", "last week", None])
def test_asks_for_the_date_when_it_is_unclear(when):
    got = ai.keep_what_was_said(answer(labs=[{"test": "crp", "value": 12.4, "words": "CRP was 12.4", "date": when}]), SAID, TODAY)
    assert got["labs"][0]["date"] is None


def test_same_symptom_twice_keeps_the_stronger():
    got = ai.keep_what_was_said(answer(symptoms=[symptom("knuckles"), symptom("full of glass", 4, "really bad")]), SAID, TODAY)
    assert [s["level"] for s in got["symptoms"]] == [4]


def test_curly_quotes_and_other_languages_still_match():
    assert ai.keep_what_was_said(answer(symptoms=[symptom("can't bend")]), "I can’t  bend", TODAY)["symptoms"]
    assert ai.keep_what_was_said(answer(symptoms=[symptom("మోకాళ్ళు")]), "ఈరోజు మోకాళ్ళు నొప్పి", TODAY)["symptoms"]


# ------------------------------------------------------------ talking to the AI

def test_sends_only_the_words_and_the_date(monkeypatch):
    fake = FakeAI(monkeypatch, answer())
    ai.understand(SAID, None, KEY)
    assert set(fake.sent()) == {"today", "said"} and fake.sent()["said"] == SAID


def test_one_company_is_named_for_both_models():
    """People agree to that company, so a request must never go to another one."""
    from pathlib import Path
    assert MODEL.endswith(":deepinfra") and SPEECH_MODEL.endswith(":deepinfra")
    web = Path(__file__).parents[2] / "web/src/screens"
    for screen in ("TellMe.tsx", "Settings.tsx"):
        assert "DeepInfra" in (web / screen).read_text(encoding="utf-8")


def test_wrong_phone_clock_is_ignored(monkeypatch):
    fake = FakeAI(monkeypatch, answer())
    ai.understand("x", "1999-01-01", KEY)
    assert "1999" not in fake.sent()["today"]


@pytest.mark.parametrize("reply,kw", [
    (RuntimeError(SAID), {}), ({"help": "none"}, {}), (SAID, {}), (answer(), {"stop": "length"}),
    (answer(), {"status": 402}), (answer(symptoms=[{"field": "joint_pain"}]), {})])
def test_problems_are_reported_without_the_words(monkeypatch, reply, kw):
    FakeAI(monkeypatch, reply, **kw)
    with pytest.raises(Unavailable) as e:
        ai.understand(SAID, None, KEY)
    assert "shrimp" not in str(e.value) and e.value.__cause__ is None


def test_an_unknown_kind_of_help_is_not_passed_on():
    assert ai.keep_what_was_said(answer(help="<b>x</b>"), SAID, TODAY)["help"] == "none"


# ------------------------------------------------------------ the endpoints

@pytest.fixture
def make(monkeypatch):
    def build(reply=None, key="key"):
        engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
        Base.metadata.create_all(engine)
        sf = sessionmaker(bind=engine, expire_on_commit=False, future=True)
        fake = FakeAI(monkeypatch, reply if reply is not None else answer())
        client = TestClient(create_app(sf, Settings(dev_auth=True, ai_token=key)), raise_server_exceptions=False)
        return client, fake, sf
    return build


def agree(client, granted=True):
    client.put("/v1/me/consent", json={"consent_type": "ai_understanding", "granted": granted}, headers=ME)


def ask(client):
    return client.post("/v1/understand", json={"text": SAID}, headers=ME)


def test_nothing_is_sent_without_consent(make):
    client, fake, _ = make()
    client.put("/v1/me/consent", json={"consent_type": "tfm_ai_processing", "granted": True}, headers=ME)
    assert ask(client).status_code == 403
    agree(client)
    assert ask(client).status_code == 200
    agree(client, False)
    assert ask(client).status_code == 403
    assert len(fake.asked) == 1


def test_one_persons_consent_does_not_cover_another(make):
    client, fake, _ = make()
    agree(client)
    assert client.post("/v1/understand", json={"text": SAID}, headers={"X-Dev-User": "person-2"}).status_code == 403
    assert not fake.asked


def test_off_without_a_key(make):
    client, _, _ = make(key="")
    agree(client)
    r = ask(client)
    assert r.status_code == 503 and "ai_off" in r.text


def test_suggests_but_saves_nothing(make):
    client, _, sf = make(answer(symptoms=[symptom("full of glass", 4, "really bad")]))
    agree(client)
    assert ask(client).json()["symptoms"][0]["level"] == 4
    with sf() as s:
        assert s.scalar(select(func.count()).select_from(SymptomLog)) == 0
        assert s.scalar(select(func.count()).select_from(DietaryLog)) == 0


def test_words_stay_out_of_the_logs(make, caplog):
    client, _, _ = make(RuntimeError(SAID))
    agree(client)
    with caplog.at_level(logging.DEBUG):
        r = ask(client)
    assert r.status_code == 503 and "ai_unavailable" in r.text
    assert "shrimp" not in caplog.text + r.text


def test_long_messages_and_strangers_are_refused(make):
    client, fake, _ = make()
    agree(client)
    assert client.post("/v1/understand", json={"text": "x" * 2001}, headers=ME).status_code == 422
    assert client.post("/v1/understand", json={"text": SAID}).status_code == 401
    assert not fake.asked


# ------------------------------------------------------------ recordings

def speak(client, sound=b"sound" * 300, kind="audio/webm;codecs=opus", who=ME):
    return client.post("/v1/transcribe", content=sound, headers={**who, "Content-Type": kind})


def test_a_recording_becomes_words_and_is_not_kept(make):
    client, fake, sf = make(" My knees hurt ")
    agree(client)
    assert speak(client).json()["text"] == "My knees hurt"
    name, sound, kind = fake.asked[0][1]["files"]["file"]
    assert (name, kind, fake.asked[0][1]["data"]) == ("speech.webm", "audio/webm", {"model": SPEECH_MODEL})
    with sf() as s:
        assert s.scalar(select(func.count()).select_from(SymptomLog)) == 0


def test_iphone_recordings_work_too(make):
    client, fake, _ = make("hello")
    agree(client)
    assert speak(client, kind="audio/mp4").status_code == 200
    assert fake.asked[0][1]["files"]["file"][0] == "speech.m4a"


def test_nobody_is_heard_without_consent(make):
    client, fake, _ = make("hello")
    assert speak(client).status_code == 403
    assert speak(client, who={}).status_code == 401
    assert not fake.asked


def test_only_short_recordings(make):
    client, fake, _ = make("hello")
    agree(client)
    assert speak(client, sound=b"x" * (2 * 1024 * 1024)).status_code == 200
    assert speak(client, sound=b"x" * (3 * 1024 * 1024)).status_code == 413
    assert speak(client, sound=b"").status_code == 422
    assert speak(client, kind="text/html").status_code == 415
    # Everything else keeps the small limit.
    assert client.post("/v1/log/meal", content=b"x" * 70_000, headers=ME).status_code == 413
    assert len(fake.asked) == 1


# ------------------------------------------------------------ the check that uses the real AI

def test_the_judge_notices_mistakes():
    case = {"said": SAID, "symptoms": {"joint_pain": [4]}, "meals": ["shrimp"]}
    good = {"help": "none", "labs": [], "symptoms": [{"field": "joint_pain", "level": 4, "day": "today"}],
            "meals": [{"description": "Shrimp curry", "blamed": False, "day": "today"}]}
    assert judge(case, good) == ([], [])
    assert judge(case, {**good, "meals": []})[1]
    assert judge(case, {**good, "help": "urgent"})[1]
    assert judge(case, {**good, "symptoms": good["symptoms"] + [{"field": "fatigue", "level": None, "day": "today"}]})[0]
