"""Trained-model loading: used when present, never fatal when absent."""

import joblib
import pytest

from immunosense.agents.biomarker.constants import QUANTILES
from server.api.config import Settings
from server.api.model_store import load_biomarker_models
from server.api.service import EvaluationService


class _Const:
    def __init__(self, v):
        self.v = v

    def predict(self, x):
        return [self.v]


@pytest.fixture
def model_dir(tmp_path):
    d = tmp_path / "agent1_layer1"
    d.mkdir()
    for q in QUANTILES:
        joblib.dump(_Const(q * 10), d / f"crp_quantile_{int(q * 100):02d}.pkl")
    return tmp_path


def _settings(**kw):
    return Settings(**{"model_dir": "", "hf_model_repo": "", "enable_biomarker_layer2": False, **kw})


def test_nothing_configured_loads_nothing():
    assert load_biomarker_models(_settings()) == (None, None, None)


def test_missing_folder_does_not_crash(tmp_path):
    assert load_biomarker_models(_settings(model_dir=str(tmp_path / "nope"))) == (None, None, None)


def test_download_failure_does_not_crash(monkeypatch):
    import huggingface_hub

    def boom(*a, **k):
        raise OSError("offline")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", boom)
    assert load_biomarker_models(_settings(hf_model_repo="o/n")) == (None, None, None)


def test_hf_download_is_pinned_and_skips_layer2(monkeypatch, model_dir):
    import huggingface_hub
    seen = {}

    def fake(repo, **kw):
        seen.update(kw, repo=repo)
        return str(model_dir)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake)
    baseline, layer2, version = load_biomarker_models(
        _settings(hf_model_repo="o/n", hf_model_revision="abc", hf_token="t"))
    assert baseline is not None and layer2 is None
    assert version == model_dir.name  # the commit folder
    assert (seen["repo"], seen["revision"], seen["token"]) == ("o/n", "abc", "t")
    assert seen["allow_patterns"] == ["agent1_layer1/*"]


def test_service_hands_models_to_the_agent(session_factory, model_dir):
    svc = EvaluationService(session_factory, _settings(model_dir=str(model_dir)))
    agent = svc._make_conductor("RA").registry.get("agent1_biomarker").agent
    assert agent.crp_baseline is not None and agent.layer2 is None


def test_health_says_which_models_are_loaded(session_factory, model_dir):
    from fastapi.testclient import TestClient

    from server.api.app import create_app
    for settings, want in ((_settings(model_dir=str(model_dir)), "local"), (_settings(), "none")):
        body = TestClient(create_app(session_factory, settings)).get("/health").json()
        assert (body["status"], body["models"]) == ("ok", want)


def test_token_not_in_settings_repr():
    assert "s3cret" not in repr(_settings(hf_token="s3cret"))
