"""The 0-1 flare signal each agent hands to the Conductor.

Every agent puts ``data["flare_signal"]`` on its AgentOutput:
    0..1   how strongly today's data points toward a flare
    None   the agent has no usable evidence, so it must not move the score

The agent's vector is for JEPA and is NOT a flare signal: its units differ by
agent (ms, bpm, probabilities), so averaging it means nothing.

All cut-offs here are provisional product choices, not clinical thresholds.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

SIGNAL_KEY = "flare_signal"

# Same symptom weights the notebook pipeline uses for its daily flare score.
SYMPTOM_WEIGHTS = {
    "fatigue": 0.20, "joint_pain": 0.20, "brain_fog_severity": 0.15,
    "gi_distress": 0.10, "skin_severity": 0.10, "sleep_severity": 0.10,
    "energy_severity": 0.10, "wellness_severity": 0.05,
}
FLARE_BUTTON_FLOOR = 0.80
PERSONAL_MIN_DAYS = 7      # history needed before "your usual" counts
PERSONAL_FULL_DAYS = 14
PERSONAL_MAX_WEIGHT = 0.5
MIN_SPREAD = 1.5           # points on the 0-10 scale; repeated taps have IQR 0

# (x, signal) points, linear in between, flat outside.
CRP_PERCENTILE_KNOTS = ((0.50, 0.0), (0.95, 0.6), (0.99, 1.0))
ESR_RATIO_KNOTS = ((1.0, 0.0), (2.0, 0.6), (3.0, 1.0))  # ESR / upper limit for age, sex

ENV_LEVELS = {
    "good": 0.0, "low": 0.0, "stable": 0.0,
    "moderate": 0.3, "moderate_change": 0.3,
    "unhealthy_sensitive": 0.6, "high": 0.6, "large_change": 0.6,
    "unhealthy": 0.8, "very_high": 0.8,
    "very_unhealthy": 1.0, "hazardous": 1.0, "extreme": 1.0,
}
_ENV_FIELD = {
    "pm25": "pm25_ug_m3", "ozone": "ozone_ppb", "uv": "uv_index",
    "barometric": "barometric_change_kpa", "pollen": "pollen_index",
}


def _ramp(x: float, knots) -> float:
    xs, ys = zip(*knots)
    return float(np.interp(x, xs, ys))


def _mean_and_peak(values: dict) -> float:
    """Half the weighted mean, half the worst value: one severe symptom counts."""
    total = sum(SYMPTOM_WEIGHTS[f] for f in values)
    mean = sum(SYMPTOM_WEIGHTS[f] * v for f, v in values.items()) / total
    return 0.5 * mean + 0.5 * max(values.values())


def symptom_signal(summary, baselines: Optional[dict] = None) -> Optional[float]:
    """Severity today, blended with change from the person's own usual level."""
    raw = {f: getattr(summary, f, None) for f in SYMPTOM_WEIGHTS}
    raw = {f: min(10.0, max(0.0, float(v))) for f, v in raw.items() if v is not None}

    signal = None
    if raw:
        signal = _mean_and_peak({f: v / 10.0 for f, v in raw.items()})
        usable = {f: b for f, b in (baselines or {}).items()
                  if f in raw and b.get("n_clean", 0) >= PERSONAL_MIN_DAYS}
        if usable:
            change = {
                f: min(1.0, max(0.0, (raw[f] - b["median"])
                                / max(b["iqr"], MIN_SPREAD) / 3.0))
                for f, b in usable.items()
            }
            days = min(b["n_clean"] for b in usable.values())
            w = PERSONAL_MAX_WEIGHT * min(1.0, days / PERSONAL_FULL_DAYS)
            signal = (1 - w) * signal + w * _mean_and_peak(change)

    if getattr(summary, "flare_button_pressed", False):
        pressed = max(FLARE_BUTTON_FLOOR, float(getattr(summary, "flare_score", 0.0) or 0.0))
        signal = max(signal or 0.0, min(1.0, pressed))
    return signal


def esr_upper_limit(age: float, sex: int) -> float:
    """Miller 1983: men age/2, women (age + 10)/2 mm/h. NHANES sex: 1 male, 2 female."""
    return max(10.0, (age + (10.0 if sex == 2 else 0.0)) / 2.0)


def lab_signal(crp_percentile: Optional[float], esr: Optional[float],
               age: float, sex: int) -> tuple:
    """(signal, confidence) from inflammation labs only, never from a disease guess."""
    parts, confidence = [], 0.0
    if crp_percentile is not None:
        parts.append(_ramp(crp_percentile, CRP_PERCENTILE_KNOTS))
        confidence += 0.6
    if esr is not None:
        parts.append(_ramp(float(esr) / esr_upper_limit(age, sex), ESR_RATIO_KNOTS))
        confidence += 0.3
    return (max(parts) if parts else None), round(confidence, 2)


def environment_signal(summary) -> Optional[float]:
    """Worst measured exposure. Made-up (synthetic) readings are ignored."""
    stamps = summary.feature_confidence or {}
    levels = [ENV_LEVELS.get(level, 0.0)
              for name, level in (summary.threshold_alerts or {}).items()
              if level is not None and stamps.get(_ENV_FIELD.get(name)) == "real"]
    return max(levels) if levels else None


def wearable_signal(reading: dict, alerts: list, has_baseline: bool) -> Optional[float]:
    """Stress score, raised by alerts. Needs the person's own baseline first."""
    if not has_baseline:
        return None
    floor = {"critical": 0.8, "warning": 0.5}
    return max([float(reading.get("wearable_stress_score") or 0.0)]
               + [floor.get(a.get("severity"), 0.0) for a in alerts])

