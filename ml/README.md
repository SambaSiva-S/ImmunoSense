# Model pipeline

    change training code on main -> train -> quality gate -> private Hugging Face repo
                                                                    |
                    API downloads the "production" tag at startup <-+

- `python -m immunosense.agents.biomarker.train` trains. The workflow uses the NHANES 2021-2023 files in `data/nhanes`.
- `ml/evaluate_models.py` checks held-out results and stops the pipeline if they are poor.
- `ml/publish_models.py` uploads to Hugging Face and moves the `production` tag. Needs `HF_TOKEN` with write access.
- `server/api/model_store.py` loads the models in the API.

API settings: `HF_MODEL_REPO` and `HF_TOKEN` (read access). Leave them unset to run without
trained models. To go back to older models, set `HF_MODEL_REVISION` to that commit and restart.

## Why Layer 2 is off (`ENABLE_BIOMARKER_LAYER2=0`)

It predicts a disease, which is a diagnosis and says nothing about whether a flare is near.
The flare score uses CRP and ESR only (`immunosense/agents/common/flare_signal.py`), so
turning Layer 2 on adds memory use and does not change the score.
