"""Quality gate: check freshly trained biomarker models before they are published.

Exits non-zero (which stops the pipeline) if any check fails. Writes metrics.json and
a model card (README.md) next to the models.

    python -m ml.evaluate_models --artifact-root artifacts --nhanes-dir data/nhanes \
        --rheumatic-xlsx "data/rheumatic/Rheumatic and Autoimmune Disease Dataset.xlsx"
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from importlib.metadata import version
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from immunosense.agents.biomarker.agent import BiomarkerAgent
from immunosense.agents.biomarker.constants import ALL_INPUT_FEATURES, NHANES_FILES
from immunosense.agents.biomarker.layer1.train import prepare_nhanes_dataset
from immunosense.agents.biomarker.layer2.encoder import get_similarities
from immunosense.agents.biomarker.layer2.fusion import fuse_predictions
from immunosense.agents.biomarker.layer2.train import prepare_rheumatic_dataset

MAX_COVERAGE_ERROR = 0.07   # |held-out coverage - target quantile|
MIN_FUSED_ACCURACY = 0.80   # 7-class, held-out 10%


def layer1_coverage(baseline, df: pd.DataFrame, seed: int) -> dict:
    # Same split as layer1/train.py, so these rows were not trained on.
    x = df[["Age", "Sex", "BMI"]].astype(float).values
    y = df["CRP"].astype(float).values
    _, x_test, _, y_test = train_test_split(x, y, test_size=0.2, random_state=seed)
    return {f"{q:.2f}": round(float((y_test <= m.predict(x_test)).mean()), 4)
            for q, m in baseline.models.items()}


def layer2_accuracy(bundle, xlsx: Path, seed: int) -> dict:
    x, y, _, _, names = prepare_rheumatic_dataset(xlsx, verbose=False)
    # Same split as layer2/train.py.
    _, x_test, _, y_test = train_test_split(
        x, y, test_size=0.1, random_state=seed, stratify=y)
    frame = pd.DataFrame(x_test, columns=ALL_INPUT_FEATURES)
    b = bundle.lgb_model.predict_proba(frame)
    c = bundle.xgb_model.predict_proba(frame)
    scaled = bundle.scaler.transform(frame)
    fused = [
        fuse_predictions(get_similarities(bundle.encoder.encode_single(scaled[i]),
                                          bundle.centroids), b[i], c[i], names)[0]
        for i in range(len(y_test))
    ]
    return {
        "n_test": len(y_test),
        "lightgbm": round(float((b.argmax(1) == y_test).mean()), 4),
        "xgboost": round(float((c.argmax(1) == y_test).mean()), 4),
        "fused": round(float((np.array(fused) == y_test).mean()), 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", type=Path, default=Path("artifacts"))
    ap.add_argument("--nhanes-dir", type=Path, default=Path("data/nhanes"))
    ap.add_argument("--rheumatic-xlsx", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    agent = BiomarkerAgent()
    agent.load_models(a.artifact_root / "agent1_layer1", a.artifact_root / "agent1_layer2")
    df = prepare_nhanes_dataset({f: a.nhanes_dir / f for f in NHANES_FILES}, verbose=False)

    coverage = layer1_coverage(agent.crp_baseline, df, a.seed)
    accuracy = layer2_accuracy(agent.layer2, a.rheumatic_xlsx, a.seed)
    worst = max(abs(c - float(q)) for q, c in coverage.items())

    failures = []
    if worst > MAX_COVERAGE_ERROR:
        failures.append(f"Layer 1 coverage off by {worst:.3f} (limit {MAX_COVERAGE_ERROR})")
    if accuracy["fused"] < MIN_FUSED_ACCURACY:
        failures.append(f"Layer 2 accuracy {accuracy['fused']:.3f} (minimum {MIN_FUSED_ACCURACY})")

    metrics = {
        "passed": not failures, "failures": failures,
        "layer1_held_out_coverage": coverage, "layer2_test_accuracy": accuracy,
        "trained_with": {"python": platform.python_version(), **{
            p: version(p) for p in ("lightgbm", "xgboost", "scikit-learn", "torch", "numpy")}},
    }
    (a.artifact_root / "metrics.json").write_text(json.dumps(metrics, indent=2))
    rows = "\n".join(f"| {q} | {c:.3f} |" for q, c in coverage.items())
    (a.artifact_root / "README.md").write_text(f"""# ImmunoSense biomarker models

Research and wellness use only. Not a medical device, not clinically validated.

**Layer 1** (`agent1_layer1/`): LightGBM quantile regression, age + sex + BMI to hs-CRP,
trained on NHANES adults.

| Target quantile | Held-out coverage |
|---|---|
{rows}

**Layer 2** (`agent1_layer2/`): 7-class rheumatic disease classifier (LightGBM, XGBoost,
contrastive encoder). Held-out accuracy {accuracy['fused']:.1%} on {accuracy['n_test']} rows
of the same dataset, which says nothing about real patients. **Off by default in the API**:
it predicts a diagnosis, and the Conductor reads its output as a "reassuring" flare signal.
""")
    print(json.dumps(metrics, indent=2))
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
