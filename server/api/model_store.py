"""Fetch trained model artifacts for the API at startup.

Source, in order:
  1. MODEL_DIR        a local folder holding agent1_layer1/ (and agent1_layer2/)
  2. HF_MODEL_REPO    a Hugging Face model repo, downloaded once at startup
                      (HF_MODEL_REVISION pins a version, HF_TOKEN reads a private repo)

Nothing configured, or anything going wrong, returns None: the API still boots and
the biomarker agent runs without trained models, exactly as it did before.

The artifacts are pickles, which can run code when loaded. Only point this at a repo
you control.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from immunosense.agents.biomarker.layer1.crp_baseline import CRPBaseline
from server.api.config import Settings
from server.api.tracelog import log


def resolve_model_dir(settings: Settings) -> Optional[Path]:
    if settings.model_dir:
        return Path(settings.model_dir)
    if not settings.hf_model_repo:
        return None
    from huggingface_hub import snapshot_download

    allow = ["agent1_layer1/*"]
    if settings.enable_biomarker_layer2:
        allow.append("agent1_layer2/*")
    return Path(snapshot_download(
        settings.hf_model_repo,
        revision=settings.hf_model_revision or None,
        token=settings.hf_token or None,
        allow_patterns=allow,
    ))


def load_biomarker_models(settings: Settings) -> tuple:
    """Return (crp_baseline, layer2_bundle, version); any may be None.

    version is the Hugging Face commit the models came from ("local" for MODEL_DIR).
    """
    try:
        root = resolve_model_dir(settings)
        if root is None:
            log.info("No trained models configured; biomarker agent runs without them.")
            return None, None, None
        baseline = CRPBaseline.load(root / "agent1_layer1")
    except Exception as exc:  # noqa: BLE001
        log.error(f"Trained models not loaded; biomarker runs without them: {exc}")
        return None, None, None

    layer2 = None
    if settings.enable_biomarker_layer2:
        try:
            from immunosense.agents.biomarker.layer2.pipeline import Layer2Bundle
            layer2 = Layer2Bundle.load(root / "agent1_layer2")
        except Exception as exc:  # noqa: BLE001
            log.error(f"Layer 2 not loaded: {exc}")
    log.info(f"Trained biomarker models loaded (layer1=yes, layer2={'yes' if layer2 else 'no'})")
    # Hugging Face stores each download in a folder named after its commit.
    return baseline, layer2, "local" if settings.model_dir else root.name
