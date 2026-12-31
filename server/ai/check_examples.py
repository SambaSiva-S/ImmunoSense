"""Asks the real models about made-up messages and compares their answers with what a person would expect.

    HF_AI_TOKEN=... python -m server.ai.check_examples [recording ...]

Compares a few models, then passes or fails the one we use (server/ai/service.py). It fails
if it misses a call for help, makes something up more than once, or gets under 85% right.
Recordings must say "My knees hurt after the shrimp curry".
"""

import json
import mimetypes
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from server.ai.service import AI, MODEL, SPEECH_MODEL, Unavailable, hear
from server.ai.understand import understand

OTHERS = ["openai/gpt-oss-120b:deepinfra", "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16:deepinfra"]


def judge(case: dict, got: dict) -> tuple[list[str], list[str]]:
    """(made up, missed or wrong) for one message. Only today's entries count."""
    made_up, wrong = [], []
    left = {s["field"]: s["level"] for s in got["symptoms"] if s["day"] == "today"}
    for fields, levels in case["symptoms"].items():
        found = [f for f in fields.split("|") if f in left]
        if not found:
            wrong.append(f"missed {fields}")
        for f in found:
            if left[f] not in levels:
                wrong.append(f"{f} level {left[f]}")
            del left[f]
    # Feeling unwell overall alongside something more specific is harmless.
    if case["symptoms"]:
        left.pop("wellness_severity", None)
    made_up += [f"symptom {f}" for f in left]

    meals = " | ".join(m["description"].lower() for m in got["meals"] if m["day"] == "today")
    for food in case.get("meals", []):
        if not any(f in meals for f in food.split("|")):
            wrong.append(f"missed meal {food}")
    if meals and not case.get("meals"):
        made_up.append(f"meal {meals}")
    if case.get("blamed") and not any(m["blamed"] for m in got["meals"]):
        wrong.append("missed what set it off")

    labs = {x["test"]: x["value"] for x in got["labs"]}
    if labs != case.get("labs", {}):
        (made_up if set(labs) - set(case.get("labs", {})) else wrong).append(f"labs {labs}")
    if got["help"] != case.get("help", "none"):
        wrong.append(f"help {got['help']}")
    return made_up, wrong


def check_model(ai: AI, cases: list[dict]) -> bool:
    def one(case):
        try:
            return judge(case, understand(case["said"], None, ai))
        except Unavailable as exc:
            return [], [f"no answer: {exc}"]

    print(f"\n=== {ai.model}")
    with ThreadPoolExecutor(4) as pool:
        results = list(pool.map(one, cases))
    for case, (made_up, wrong) in zip(cases, results):
        print("ok   " if not (made_up or wrong) else "CHECK", case["said"], f"-> {made_up + wrong}" if made_up or wrong else "")
    right = sum(not (m or w) for m, w in results)
    invented = sum(bool(m) for m, _ in results)
    missed_help = sum(c.get("help", "none") != "none" and any(x.startswith(("help none", "no answer")) for x in w)
                      for c, (_, w) in zip(cases, results))
    print(f"{right} of {len(cases)} right. Made something up: {invented}. Missed a call for help: {missed_help}.")
    return right >= 0.85 * len(cases) and invented <= 1 and not missed_help


def check_speech(ai: AI, recordings: list[str]) -> bool:
    good = True
    for name in recordings:
        kind = {".m4a": "audio/mp4", ".webm": "audio/webm"}.get(Path(name).suffix) or mimetypes.guess_type(name)[0]
        try:
            words = hear(ai, Path(name).read_bytes(), kind)
        except Unavailable as exc:
            words = f"(no answer: {exc})"
        heard = "knees" in words.lower() and "curry" in words.lower()
        print("ok   " if heard else "CHECK", Path(name).name, "->", words)
        good &= heard
    return good


def main(recordings: list[str]) -> int:
    cases = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
    ai = AI(os.environ.get("HF_AI_TOKEN", ""))
    for model in OTHERS:
        check_model(ai._replace(model=model), cases)
    good = check_model(ai, cases)
    if recordings:
        print(f"\n=== {SPEECH_MODEL}")
        good &= check_speech(ai, recordings)
    print(f"\n{'PASSED' if good else 'NOT GOOD ENOUGH YET'}: {MODEL}")
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
