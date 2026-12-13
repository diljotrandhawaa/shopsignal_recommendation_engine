# Train + evaluate ALS trials with MLflow (random 80/20 event split)

**What this does, in plain words.** It takes the Gold table that `pipelines/raw_to_gold` builds (every January–March
2020 event of the customers who bought something in each of those three months). It hides a random 20 % of the
events, trains an ALS recommender on the other 80 %, and checks how many of the hidden products show up in each
customer's top 5 / 10 / 20 list. Each "trial" is one weighting recipe: how much a view, a cart or a purchase counts,
how fast old events fade, and the ALS settings. Every trial becomes one **MLflow run** holding its settings, all
scores, a few files, and the trained model, which you can load later to make recommendations.

**Out of the box it runs exactly one trial: `trial18_reference`**, our Round 1 Trial 18 recipe (weights view 1 /
cart 3 / purchase 10, half-lives 1 / 1 / 7 days, square root after summing, alpha 5, rank 20, regParam 0.1, maxIter 10,
seed −7777456287253977377). It runs on the same random-event seed-226 split that produced our reference result
(`models/runs/als_random_split_001/`). Other recipes plug in as small JSON files.

Nothing here has been run on Databricks. Only the local tests (bottom of this page) were run.

## Files

| File | Role |
|---|---|
| `pipeline_config.py` | Settings (`DEFAULTS`) + widget helper, same pattern as `raw_to_gold`. **Edit `catalog` and `teammate` here.** |
| `als_trial_lib.py` | All the logic that produces numbers: split expression, strengths, spec checks, exact Top-K, metrics, MLflow model class. Copied from `models/als_random_split_80_20_jan_mar.py` and `models/parallel_pipeline/als_parallel_lib.py`. |
| `01_prepare_random_split.py` | Notebook. Run once per split: writes train / holdout / history / metadata tables. |
| `02_train_evaluate_trial.py` | Notebook. One trial: strengths → ALS → Top-20 → metrics → MLflow run + results row. |
| `trials/trial18_reference.json` | The default trial (Trial 18). |
| `trials/trials_example.json` | A combined file listing several trials (Trial 18 + three untuned examples). |
| `databricks.yml`, `resources/train_eval_job.yml` | Asset Bundle: job `prepare → for_each trial → train_evaluate`. |
| `tests/test_static.py` | Local tests (no Spark). |
| `.venv_local_tests/` | Local test virtualenv only (numpy, pandas, mlflow-skinny). **Do not upload**; safe to delete. |

## Prerequisites

1. A Databricks workspace (Free Edition is fine, serverless compute).
2. The Gold table `<your_catalog>.gold.events_jan_mar_recurring_buyers` from `pipelines/raw_to_gold`
   (user_id BIGINT, product_id BIGINT, event_type STRING, event_time TIMESTAMP). It should have 7,734,928 rows and
   39,898 users. 01 prints a warning, not an error, if your counts differ.
3. Permission to create a schema (`ml` by default) in that catalog.

## Configure

Open `pipeline_config.py` and change `DEFAULTS`:
* `catalog`: your catalog (the one holding the Gold table);
* `teammate`: your name. It is saved as a tag on every MLflow run, so runs can be told apart after they are combined;
* optional: `work_schema` (default `ml`), `mlflow_experiment` (default `/Users/{current_user}/data226_als_random_split`,
  where `{current_user}` is filled in at run time), `round` (a label for a batch of trials).

Leave the split settings alone if you want our numbers: `split_mode=random_event`, `split_seed=226`,
`train_fraction=0.8`, `recency_reference_utc=2020-04-01T00:00:00Z`, `exclude_training_pairs=false` (products a
customer already touched in training stay in their list and count as hits).

When you use the bundle, set the same values with `--var` (see below). The bundle variables have the same defaults
as `DEFAULTS`, and a test checks that they match.

## Run

### A. Asset Bundle (Databricks CLI ≥ 0.218, from this folder)
```
databricks bundle validate -t dev
databricks bundle deploy   -t dev --var="catalog=my_catalog" --var="teammate=alex"
databricks bundle run train_eval_mlflow -t dev
```
The job runs `prepare` (01), then a **for_each** over the job parameter `trial_ids` (default `["trial18_reference"]`)
with `concurrency` 4 (bundle variable; keep it between 1 and 5). Each iteration runs 02 with `trial_id = <element>`.
A trial depends only on `prepare`, not on the other trials. Running more trials, for example:
```
databricks bundle run train_eval_mlflow -t dev --params trials_file=trials/trials_example.json,trial_ids='["purchase_heavy","slow_decay_log1p"]',round=r2
```
When the split already exists with identical parameters, a later run's `prepare` skips (writes nothing). A different
split under the same `split_id` is refused.

### B. Without the bundle (workspace UI only)
1. Create one workspace folder and import these **6 files** into it, **all in the same folder**:
   `pipeline_config.py`, `als_trial_lib.py`, `01_prepare_random_split.py`, `02_train_evaluate_trial.py`, and the
   folder `trials/` holding `trial18_reference.json` and `trials_example.json`. Import file by file: a zip import
   only showed subfolders in our raw_to_gold test. The two `.py` modules must stay plain files, not notebooks.
2. Edit `pipeline_config.py` (catalog, teammate).
3. Open `01_prepare_random_split`, attach serverless, Run all (once).
4. Open `02_train_evaluate_trial`, Run all. The `trial_id` widget defaults to `trial18_reference`. For another
   trial, set the `trial_id` widget (plus `trials_file` for a combined file), or paste a spec into `trial_spec_json`.
   If MLflow is missing, the first cell installs it and restarts Python; then Run all again.
5. Optional: Jobs → Create job → task `prepare` (notebook 01) → task `trials` of type *For each* with inputs
   `["trial18_reference"]`, nested notebook task 02 with parameter `trial_id = {{input}}`, concurrency 4.

## Plugging in weights: writing a new trial

A trial is one JSON object. Every recipe setting comes from it, and nothing is hard-coded in the notebooks.
```json
{
  "trial_id": "my_trial_01",
  "label": "free text, optional",
  "event_weights":  {"view": 1.0, "cart": 3.0, "purchase": 10.0},
  "half_life_days": {"view": 1.0, "cart": 1.0, "purchase": 7.0},
  "compression": "sqrt",
  "alpha": 5.0,
  "rank": 20,
  "regParam": 0.1,
  "maxIter": 10,
  "seed": -7777456287253977377
}
```
* **Required:** `trial_id` (letters/digits/`_.-`, ≤ 64 characters), `event_weights` and `half_life_days`
  (exactly view/cart/purchase, all > 0; half-life ≤ 3650 days), `compression` (`none | sqrt | log1p`),
  `alpha` (0 < α ≤ 1000), `rank` (integer 1..500).
* **Optional (defaults in brackets):** `regParam` [0.1, ≥ 0], `maxIter` [10, 1..100], `seed`
  [−7777456287253977377], `numUserBlocks`/`numItemBlocks` [10], `checkpointInterval` [10], `nonnegative` [false],
  `candidate_id`, `label`, `purchase_half_life_exact` {numerator, denominator}.
  `implicitPrefs` must stay `true` and `coldStartStrategy` must stay `"nan"`.
* Unknown keys are **rejected** (catches typos such as `rnak`). The checks are `validate_spec` / `normalize_spec`
  in `als_trial_lib.py`.
* Strength of one (customer, product) pair = compression( Σ over its training events of
  `weight[event] × 2^(−age_days / half_life[event])` ), where age is counted back from `recency_reference_utc`.
  Compression is applied **after** summing.
* Save the trial as `trials/<trial_id>.json`, or add it to a combined file `{"trials": [ ... ]}` (see
  `trials/trials_example.json`) and pass `trials_file`. Then list its id in `trial_ids` (job) or the
  `trial_id` widget (notebook).
* `(split_id, round, trial_id)` must be new. To re-run a trial, use a new `round` label.

## What gets logged to MLflow (one run per trial)

Experiment: `mlflow_experiment` (default `/Users/<you>/data226_als_random_split`). Run name: `<round>-<trial_id>`.

* **Params:** the flattened normalized spec: `trial_id`, `label`, `event_weights.view|cart|purchase`,
  `half_life_days.view|cart|purchase`, `compression`, `alpha`, `rank`, `regParam`, `maxIter`, `seed`,
  `numUserBlocks`, `numItemBlocks`, `checkpointInterval`, `nonnegative`, `implicitPrefs`, `coldStartStrategy`,
  plus `top_k`=20 and `eval_ks`=`5,10,20`.
* **Tags:** `split_id`, `split_mode`, `split_seed`, `train_fraction`, `split_train_fingerprint`,
  `recency_reference_utc`, `exclude_training_pairs`, `input_table`, `input_table_version`, `input_row_count`,
  `trial_id`, `round`, `teammate`, `code_sha256` (sha256 of `als_trial_lib.py` + `pipeline_config.py`),
  `spec_sha256`, `spec_source`, `spark_version`, `python_version`, `job_run_id`, `task_run_id`, `workspace_url`
  (if readable), `pipeline`.
* **Metrics:** `<outcome>.<metric>.at_<K>` for outcome ∈ {view, cart, purchase, any_interaction},
  metric ∈ {precision, recall, hit_rate, ndcg, map, mrr}, K ∈ {5, 10, 20} (e.g. `any_interaction.hit_rate.at_20`).
  Also `<outcome>.evaluated_users`, `<outcome>.target_pairs`, `coverage.unique_recommended_products`,
  `coverage.catalog_fraction`, `users.evaluated`, `train.pairs`, and `timing.*_seconds`.
* **Artifacts:** `spec/normalized_spec.json`, `metrics/metrics.json` (full metrics + coverage + strengths + effective
  ALS params + timings), `split/split_metadata.json`, `recommendations/sample_100_users.json`.
* **Model:** `model/`, an MLflow **pyfunc** holding user and item factors plus each user's training products (one
  `.npz`), the class `ALSTopKModel` (shipped through `code_paths`), an input example and an explicit signature
  (input `user_id` long; output `user_id, rank, product_id, score`; params `k`=20, `exclude_seen`=false).
  Registration in Unity Catalog is **off** unless you set `register_model_name` (e.g. `my_catalog.ml.als_trial18`).

Metric definitions match the reference notebook exactly. Binary relevance: precision = hits/K; recall =
hits/|targets|; AP denominator = min(K, |targets|); NDCG with ideal = min(K, |targets|) ones; MRR = 1/first-hit
rank. Each outcome is averaged over evaluated customers with at least one held-out product of that outcome.
any_interaction = union of the three. Evaluated customers = customers with held-out events who also have training
events. Recommendations are the exact top 20 by dot product over all trained products; ties go to the smaller
product id.

The results table `<catalog>.<work_schema>.als_mlflow_trial_results` gets one row per trial: ids, spec, MLflow run
id, headline metrics and the full `metrics_json`.

### Where to look
Workspace sidebar → **Experiments** → `data226_als_random_split`. Tick several runs → **Compare** to see params and
metrics side by side, or add columns such as `any_interaction.hit_rate.at_20` to the runs table and sort by them.
Each run's **Artifacts** tab shows the JSON files and the model.

### Load a logged model (for a UI or API)
```python
import mlflow, pandas as pd
model = mlflow.pyfunc.load_model("runs:/<run_id>/model")        # or "models:/<uc_name>/<version>" if registered
recs = model.predict(pd.DataFrame({"user_id": [383787337, 420986446]}),
                     params={"k": 10, "exclude_seen": False})   # -> user_id, rank, product_id, score
```
Unknown user ids return no rows. `exclude_seen=True` drops products the user already had in training. Only
`ALSTopKModel` and `numpy`/`pandas` are needed, not Spark. Loading and predicting was tested locally with MLflow 3.18.

## Combining runs from different teammates (described, UNTESTED)

* **Simplest:** everyone runs the same default split. Compare by the `split_id` + `split_train_fingerprint` tags.
  Equal fingerprints mean identical training events, so the scores are directly comparable.
* **Shared experiment:** if one workspace can grant the others access, everyone sets `mlflow_experiment` to that
  path. Cross-workspace logging needs a token and `MLFLOW_TRACKING_URI`; we have not tried it.
* **Export/import:** each teammate logs locally, then uses the open-source *mlflow-export-import* tool
  (`export-experiment` / `import-experiment`) to copy runs into one experiment. Tags such as `teammate`, `code_sha256`,
  `workspace_url` and `job_run_id` keep the origin visible. The `als_mlflow_trial_results` rows (with `metrics_json`)
  are a fallback that can be exported to CSV and appended into one table.

## Expected numbers for `trial18_reference` (seed-226 split)

From our run (`models/runs/als_random_split_001/report.md`). Split: 7,734,928 events → training 6,186,525 events /
2,469,398 pairs / 39,898 users / 186,590 products; holdout 1,548,403 events / 977,351 pairs / 39,849 users; 631,932
held-out pairs (64.7 %) also appear in training; **39,849 evaluated users**.

| any_interaction | K=5 | K=10 | K=20 |
|---|---|---|---|
| hit_rate | 0.7831 | 0.8475 | 0.8922 |
| precision | 0.3266 | 0.2444 | 0.1704 |
| recall | 0.1578 | 0.2172 | 0.2790 |
| ndcg | 0.3748 | 0.3377 | 0.3234 |
| map | 0.2702 | 0.2117 | 0.1853 |
| mrr | 0.5972 | 0.6060 | 0.6092 |

hit_rate@20 by outcome: purchase 0.6003 (31,974 users), cart 0.6598 (35,867), view 0.8579 (39,612).
Coverage: 452 distinct products across all lists. The split counts should match exactly, because the split is a
deterministic hash. Metrics should match to about 3–4 decimals. ALS is seeded, but different Spark/BLAS versions may
change the last digits. **Not verified in a second workspace.** This is a *hidden-interaction recovery* test, easier
than predicting the future, so do not compare these numbers with the chronological results.

## Split reproducibility (finding)

The reference does **not** use `randomSplit`/`rand(seed)`. It assigns each event with
`pmod(xxhash64(226, user_id, product_id, event_type, event_time), 1,000,000) < 800,000` (`split_column` in
`models/als_random_split_80_20_jan_mar.py`, copied unchanged into `als_trial_lib.split_column`). `xxhash64` depends
only on the row's values and column types: not on row order, file layout, partitions, cluster or workspace. So the
same Gold content with the same types (BIGINT ids, TIMESTAMP time, an INT seed literal) gives the identical split
anywhere. The timestamp is hashed as UTC microseconds, so the session time zone has no effect. No extra "hash" option
was needed: the default already is that hash. 01 asserts the column types and stores a training fingerprint; teammates
with equal fingerprints have identical splits. Risks: a Gold table built differently (other types or rows), or a future
Spark change to `xxhash64` (it has been stable through Spark 3.x).
`random_customer_product_pair` (hash of seed, user, product only) is also available.

## Troubleshooting

* **`Refusing: split tables exist ... other parameters`**: that `split_id` was built with other settings. Set a new
  `split_id`, or use `mode=overwrite`, which rebuilds the split.
* **`Refusing: ... already has (split, round, trial)`**: use a new `round`.
* **`Unexpected source schema`**: your Gold table has other column types, so the split would not match ours. Rebuild
  it with `raw_to_gold`.
* **Count WARNINGs in 01**: your Gold table differs from ours. Check the `raw_to_gold` counts first.
* **`No module named mlflow`**: in a job, check the `als_env` environment. Interactively, 02's first cell installs
  `mlflow-skinny[databricks]` and restarts Python; run all again. On serverless you can also add it in the notebook
  **Environment** side panel.
* **`environment_key` rejected for notebook tasks**: remove `environment_key` and `environments` from the job YAML.
  Serverless notebooks then use their own environment, and 02 installs MLflow itself.
* **Model logging permission error on registration**: leave `register_model_name` empty, or grant `CREATE MODEL` on
  the target schema.
* **Driver memory**: Top-K collects ~187k × 20 item factors and scores 39,849 users in batches of 256 on the driver.
  Our reference run needed about 112 s of recommendation time on serverless. Lower `concurrency` if tasks fail.

## Local tests

```
env -u PYTHONPATH -u PYTHONHOME py -3.11 tests/test_static.py                  # numpy only; skips the MLflow round trip
.venv_local_tests/Scripts/python.exe tests/test_static.py                      # + real mlflow-skinny save/load/predict
```
11 checks: notebooks parse; DEFAULTS ↔ bundle variables ↔ job parameters ↔ widgets; trial18 = reference recipe and
split defaults; spec validation (accepts the reference and examples, rejects 23 bad variants); strength formula vs a
hand value (sqrt(6.75)) and the reference functions; split expression = reference; Top-K identical to the reference
`masked_topk` and the parallel `batched_topk` (with ties and exclusions); every metric identical to the reference and
the parallel lib; MLflow metric names on the saved `result.json`; structural checks on the saved 39,849 reference
lists (20 unique products each, score desc / id asc, 452 distinct products); pyfunc predict = exact Top-K.

**Untested:** everything on Databricks (Spark code paths, the bundle, for_each, serverless environment dependencies,
MLflow logging to a Databricks experiment, UC registration, cross-workspace combining).
