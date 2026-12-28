"""Upload trained models to a private Hugging Face model repo.

    HF_TOKEN=... python -m ml.publish_models --artifact-root artifacts --repo OWNER/NAME

Refuses to publish unless evaluate_models.py passed.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.errors import RevisionNotFoundError


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact-root", type=Path, default=Path("artifacts"))
    ap.add_argument("--repo", required=True)
    a = ap.parse_args()

    metrics = json.loads((a.artifact_root / "metrics.json").read_text())
    if not metrics["passed"]:
        print("Not publishing: quality gate failed:", metrics["failures"])
        return 1

    api = HfApi(token=os.environ["HF_TOKEN"])
    commit = api.upload_folder(
        repo_id=a.repo, folder_path=a.artifact_root,
        allow_patterns=["agent1_layer1/*", "agent1_layer2/*", "metrics.json", "README.md"],
        commit_message=f"Models from {os.environ.get('GITHUB_SHA', 'local')[:7]}",
    )
    # The API loads whatever "production" points to, at its next start.
    try:
        api.delete_tag(a.repo, tag="production")
    except RevisionNotFoundError:
        pass
    api.create_tag(a.repo, tag="production", revision=commit.oid)
    print(f"Published {commit.oid} and tagged it production.")
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"version={commit.oid}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
