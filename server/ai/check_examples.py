"""Asks the real AI about made-up messages and compares its answers with what a person would expect.

    ANTHROPIC_API_KEY=... python -m server.ai.check_examples

Fails if it misses a call for help, makes something up more than once, or gets under 85% right.
"""

import json
import os
import sys
from pathlib import Path

from server.ai.understand import MODEL, Unavailable, understand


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
    left.pop("wellness_severity", None) if case["symptoms"] else None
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


def main() -> int:
    cases = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
    model = os.environ.get("UNDERSTAND_MODEL") or MODEL
    right, invented, missed_help = 0, 0, 0
    for case in cases:
        try:
            got = understand(case["said"], None, os.environ.get("ANTHROPIC_API_KEY", ""), model)
        except Unavailable as exc:
            print(f"The AI could not answer: {exc}")
            return 1
        made_up, wrong = judge(case, got)
        right += not (made_up or wrong)
        invented += bool(made_up)
        missed_help += case.get("help", "none") != "none" and got["help"] == "none"
        print("ok   " if not (made_up or wrong) else "CHECK", case["said"], "" if not (made_up or wrong) else f"-> {made_up + wrong}")
    print(f"\n{right} of {len(cases)} right with {model}. Made something up: {invented}. Missed a call for help: {missed_help}.")
    return 0 if right >= 0.85 * len(cases) and invented <= 1 and not missed_help else 1


if __name__ == "__main__":
    sys.exit(main())
