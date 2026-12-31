"""Open models from Hugging Face: Whisper hears, a chat model understands.

Requests go through our Hugging Face account. The ":deepinfra" at the end of a model
name pins the one company that runs it. Without that, each request could go to a
different company, and we could not tell people who hears them.

AI_URL can point at a private copy of the models in our own account instead
(Hugging Face Inference Endpoints), with no change to the code.
"""

from __future__ import annotations

from typing import NamedTuple

import httpx

URL = "https://router.huggingface.co/v1"
MODEL = "google/gemma-4-26B-A4B-it:deepinfra"
SPEECH_MODEL = "openai/whisper-large-v3:deepinfra"

# What browsers and phones record, and the file ending the speech model expects.
SOUNDS = {"audio/webm": "webm", "audio/ogg": "ogg", "audio/mp4": "m4a", "audio/wav": "wav", "audio/mpeg": "mp3"}


class AI(NamedTuple):
    token: str
    url: str = URL
    model: str = MODEL
    speech_model: str = SPEECH_MODEL


class Unavailable(Exception):
    """The AI can't be used right now. The message never holds what was said."""


def _post(ai: AI, path: str, **request) -> dict:
    if not ai.token:
        raise Unavailable("not switched on")
    try:
        r = httpx.post(f"{ai.url}{path}", headers={"Authorization": f"Bearer {ai.token}"}, timeout=45, **request)
    except Exception as exc:  # noqa: BLE001 - only the kind of error, never its text
        raise Unavailable(type(exc).__name__) from None
    if r.status_code != 200:
        raise Unavailable(f"HTTP {r.status_code}")  # 401: wrong token. 402: no credit left
    return r.json()


def ask(ai: AI, system: str, user: str, schema: dict) -> str:
    """The model's answer, as JSON text in the given form."""
    answer = _post(ai, "/chat/completions", json={
        "model": ai.model, "temperature": 0, "max_tokens": 4000,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "response_format": {"type": "json_schema", "json_schema": {"name": "entries", "strict": True, "schema": schema}},
    })["choices"][0]
    if answer["finish_reason"] != "stop":
        raise Unavailable(f"stopped: {answer['finish_reason']}")
    return answer["message"]["content"]


def hear(ai: AI, sound: bytes, kind: str) -> str:
    """Turns a recording into words. The recording is not kept."""
    answer = _post(ai, "/audio/transcriptions", data={"model": ai.speech_model},
                   files={"file": (f"speech.{SOUNDS[kind]}", sound, kind)})
    return str(answer["text"]).strip()
