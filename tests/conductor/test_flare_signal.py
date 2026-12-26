"""Each agent's own flare signal, and how the Conductor uses it (lr-v2)."""

from datetime import datetime, timezone
from types import SimpleNamespace as NS

import numpy as np
import pytest

from immunosense.agents.base import AgentOutput
from immunosense.agents.common.flare_signal import (
    SYMPTOM_WEIGHTS, environment_signal, esr_upper_limit, lab_signal,
    symptom_signal, wearable_signal,
)
from immunosense.conductor.calibration import load_calibration
from immunosense.conductor.fusion.statistical_fusion import StatisticalFusion
from immunosense.events.types import ConfidenceLevel


def _day(v, **over):
    return NS(**{**{f: v for f in SYMPTOM_WEIGHTS}, **over})


def _usual(level, days=14):
    return {f: {"median": level, "iqr": 0.0, "n_clean": days} for f in SYMPTOM_WEIGHTS}


class TestSymptoms:
    def test_rises_with_severity(self):
        s = [symptom_signal(_day(v)) for v in (0, 2.5, 5, 7.5, 10)]
        assert s == sorted(s) and s[0] == 0.0 and s[-1] == 1.0

    def test_one_severe_symptom_is_not_averaged_away(self):
        assert symptom_signal(_day(0, joint_pain=10)) >= 0.55

    def test_skipped_questions_are_not_zeros(self):
        assert symptom_signal(_day(None, joint_pain=8)) == pytest.approx(0.8)

    def test_change_from_usual_matters(self):
        chronic = symptom_signal(_day(7.5), _usual(7.5))
        jump = symptom_signal(_day(7.5), _usual(2.5))
        assert chronic < symptom_signal(_day(7.5)) < jump

    def test_short_history_is_ignored(self):
        assert symptom_signal(_day(7.5), _usual(7.5, days=6)) == symptom_signal(_day(7.5))

    def test_flare_button_sets_a_floor(self):
        assert symptom_signal(_day(0, flare_button_pressed=True, flare_score=0.0)) == 0.8

    def test_nothing_logged_is_no_evidence(self):
        assert symptom_signal(_day(None)) is None


class TestLabs:
    def test_normal_labs_are_zero(self):
        assert lab_signal(0.40, 8, 45, 2) == (0.0, 0.9)

    def test_very_high_crp_is_maximum(self):
        assert lab_signal(0.99, None, 45, 2) == (1.0, 0.6)

    def test_no_labs_is_no_evidence(self):
        assert lab_signal(None, None, 45, 2) == (None, 0.0)

    def test_esr_limit_uses_age_and_sex(self):
        assert esr_upper_limit(60, 1) == 30 and esr_upper_limit(60, 2) == 35


def test_environment_ignores_made_up_readings():
    alerts = {"pm25": "hazardous", "uv": "moderate"}
    fake = NS(threshold_alerts=alerts, feature_confidence={
        "pm25_ug_m3": "synthetic", "uv_index": "real"})
    assert environment_signal(fake) == 0.3
    none = NS(threshold_alerts=alerts, feature_confidence={"pm25_ug_m3": "synthetic"})
    assert environment_signal(none) is None


def test_wearable_needs_a_baseline():
    assert wearable_signal({"wearable_stress_score": 0.9}, [], False) is None
    assert wearable_signal({"wearable_stress_score": 0.1}, [{"severity": "critical"}], True) == 0.8


def _fuse(signal, version="lr-v2", agent="agent5_symptoms_mood"):
    out = AgentOutput(agent_id=agent, timestamp=datetime.now(timezone.utc),
                      data={"flare_signal": signal}, vector=np.ones(3) * 99, vector_dim=3)
    conf = NS(level=ConfidenceLevel.HIGH, per_agent=[NS(agent_id=agent, quality=1.0)])
    return StatisticalFusion(load_calibration(version)).fuse({agent: out}, conf)


class TestFusion:
    def test_probability_never_falls_as_signal_rises(self):
        p = [_fuse(s).flare_probability for s in np.linspace(0, 1, 41)]
        assert p == sorted(p)

    def test_no_jump_at_the_cut_off(self):
        assert _fuse(0.56).flare_probability - _fuse(0.54).flare_probability < 0.01
        v1 = _fuse(0.56, "lr-v1").flare_probability - _fuse(0.54, "lr-v1").flare_probability
        assert v1 > 0.09  # the old version stays reproducible

    def test_no_evidence_leaves_the_prior_alone(self):
        r = _fuse(None)
        assert r.flare_probability == pytest.approx(0.08) and r.contributions == []
