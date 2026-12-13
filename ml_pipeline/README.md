# ml_pipeline – training, evaluation and recommendations (Diljot Singh)

Implicit-feedback ALS on the Gold Jan–Mar recurring-buyer table. Every trained recipe is logged to MLflow (the logging
calls live inside the training notebook `02_train_evaluate_trial.py`). Scoring uses a batched exact Top-20 over the
whole catalogue instead of Spark's `recommendForUserSubset`.

## Files

| Path | What it does |
|---|---|
| `pipelines/train_eval_mlflow/01_prepare_random_split.py` | Builds the deterministic 80/20 random-event split (hash of event fields, seed 226) and history tables; run once |
| `pipelines/train_eval_mlflow/02_train_evaluate_trial.py` | Trains one ALS recipe, scores exact Top-20 for every holdout user, computes precision/recall/hit-rate/NDCG/MAP/MRR @5/10/20, and logs params, tags, metrics, artifacts and a pyfunc model to MLflow |
| `pipelines/train_eval_mlflow/als_trial_lib.py` | Shared library: spec validation, interaction strengths (weights × recency decay → compression), Top-K, metrics, pyfunc model class (also packaged inside the MLflow model) |
| `pipelines/train_eval_mlflow/pipeline_config.py` | Parameters (catalog, schemas, split, MLflow experiment `/Users/{current_user}/data226_als_random_split`) |
| `pipelines/train_eval_mlflow/trials/` | `trial18_reference.json` (served model recipe) and `trials_example.json` |
| `pipelines/train_eval_mlflow/databricks.yml`, `resources/train_eval_job.yml` | Asset Bundle and job definition |
| `pipelines/train_eval_mlflow/tests/test_static.py` | Local tests (needs numpy; pandas/mlflow optional) |
| `pipelines/train_eval_mlflow/README.md` | Full instructions, what MLflow logs, expected numbers |
| `pipelines/teammate_trial_file_fix/` | Simplified variant of the training notebook where the recipe is chosen with one `TRIAL_FILE` line (the version used in the teammate workspace), with its config and a file-selection test |
| `models/runs/teammate_five_model_comparison/specs/` | The five compared recipes: `trial18_reference.normalized`, `equal_weights`, `equal_memory`, `short_purchase_memory`, `stronger_confidence` |
| `models/runs/teammate_five_model_comparison/metric_comparison.csv` | Metrics of the five MLflow runs (same split fingerprint 3093220465821996) |
| `models/batched_als_recommendations/exact_topk.py` | NumPy batched exact Top-K over factor tiles with deterministic tie-breaking |
| `models/batched_als_recommendations/ranking_metrics.py` | Ranking metric helpers |
| `models/batched_als_recommendations/benchmark_body.py` | Spark-vs-NumPy benchmark (5/100/500/1,000 users) |
| `models/batched_als_recommendations/test_*.py` | Unit tests for Top-K and metrics |
| `models/runs/als_batched_topk_001/` | Benchmark report and summary CSV/JSON (1,000 users: 3.8 s vs 113.5 s, ~29×) |
| `models/parallel_pipeline/` | 74-trial parallel tuning: `01_prepare_chronological_data`, `01b_list_trials`, `02_train_recommend_trial`, `03_evaluate_trial`, `als_parallel_lib.py`, `launcher.py`, `validate_repro.py`, `configs/` (round 2/3 trial grids), `tests/test_lib.py` |
| `models/parallel_pipeline/runs/round3/recovered_job_outputs/` | Headline metrics of each of the 74 round-3 trials (+ `recovery_summary.json`) |
| `models/parallel_pipeline/runs/validation_r1_repro/metric_comparison.json` | Reproduction check against the serial Round 1 results |
| `models/als_random_split_80_20_jan_mar.py` | Original random-split notebook; reference implementation used by `test_static.py` |
| `models/runs/als_structured_search_18/prediction_notebook_v1.py`, `production_metrics_v1.py`, `models/structured_random_search_initial_18.json`, `models/evaluation_round_2.json` | Round 1 serial search notebook, metric code and Round 1/2 trial grids; reference inputs for `parallel_pipeline/tests/test_lib.py` |

## Run

```
cd ml_pipeline/pipelines/train_eval_mlflow
# set catalog (and teammate) in pipeline_config.py
databricks bundle deploy -t dev
databricks bundle run train_eval_mlflow -t dev --params trial_ids='["trial18_reference"]'
```

Local tests: `python ml_pipeline/pipelines/train_eval_mlflow/tests/test_static.py`,
`python -m unittest discover -s ml_pipeline/models/batched_als_recommendations -p "test_*.py"`,
`python ml_pipeline/models/parallel_pipeline/tests/test_lib.py`.

Expected local results without the large reference outputs: `test_static.py` 9/11 (two checks read a 22 MB saved
recommendation run, `models/runs/als_random_split_001/artifacts/`, not included) and `test_lib.py` 15/17 (two checks
read 1.8 MB Round 1 `accepted.json` files, not included). The other suites pass fully.

`models/parallel_pipeline/launcher.py` drives Databricks jobs through a local Databricks CLI; edit its CLI path,
profile and workspace folder (`/Users/<your-user>/...`) before use.

## Headline result (served recipe, `trial18_reference`)

Hit rate @20 = 0.8922, NDCG @20 = 0.3234, hit rate @10 = 0.8475 (any interaction, 39,849 evaluated customers).
