# MLflow: how runs are logged and how the API gets the model

**Experiment.** `ml_pipeline/pipelines/train_eval_mlflow/pipeline_config.py` sets
`mlflow_experiment = /Users/{current_user}/data226_als_random_split`; `{current_user}` is filled with the Databricks
user running the notebook, so each teammate logs to their own experiment in their own workspace.

**What is logged (one MLflow run per recipe),** inside `ml_pipeline/pipelines/train_eval_mlflow/02_train_evaluate_trial.py`:

- params: the normalized recipe (event weights, half-lives, compression, alpha, rank, regParam, maxIter, seed);
- tags: split id and training fingerprint, code and spec SHA-256, input table version, teammate, job IDs;
- metrics: `<view|cart|purchase|any_interaction>.<precision|recall|hit_rate|ndcg|map|mrr>.at_<5|10|20>`, coverage, timings;
- artifacts: spec, metrics, split metadata, a 100-customer recommendation sample;
- model: a pyfunc ALS model (`als_trial_lib.py` as code, factor arrays in `artifacts/als_arrays.npz`).
  Input `user_id`; output `rank`, `product_id`, `score`; params `k` and `exclude_seen`.

**Getting the model into the API.** `app/serving/shopsignal_recommendation_api/download_model.py` calls
`mlflow.artifacts.download_artifacts` for the pinned `MODEL_URI` with tracking URI `databricks://<profile>`, copies the
result into `model/` and checks `artifacts/als_arrays.npz` against the expected SHA-256 in
`app/models/runs/teammate_five_model_comparison/receipts/trial18_reference_arrays_integrity.json`.

To use your own workspace or another model:

1. Authenticate once with the Databricks CLI (`databricks auth login --host <workspace-host> --profile <profile>`).
2. In `download_model.py`, change the profile name and `MODEL_URI` (`models:/<model-id>` from the MLflow run page).
   For a different model, also update the expected hash receipt and `model_metadata.json`.
3. Run `python download_model.py` from `app/serving/shopsignal_recommendation_api`.

The fallback path in `download_model.py` (used only if the official downloader fails) imports helper scripts that are
not part of this repository, so use the official MLflow route. Never put Databricks tokens or `.databrickscfg` into
the repo or the image (`.dockerignore` blocks them).

**Swap models without rebuilding:** mount another compatible pyfunc read-only and set `SHOPSIGNAL_MODEL_PATH` and
`SHOPSIGNAL_METADATA_PATH` (see `docker-compose.yml`).
