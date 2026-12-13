# Parallel ALS pipeline (Round 1 chronological protocol)

Restructures the Round 1 serial ALS sweep into three notebooks so trials train in parallel and each
trial's evaluation starts the moment its own training finishes.

## Layout
| File | Role |
|---|---|
| `als_parallel_lib.py` | Shared code: trial-spec validation/config, exact Top-K (Round 1 logic), Round 1 metric functions, long-format flattening, Spark helpers, fast Arrow/numpy loaders |
| `01_prepare_chronological_data.py` | ALL split logic. Builds split `chrono_20200308` once; skips if already prepared with matching metadata |
| `02_train_recommend_trial.py` | One trial: strengths from the split's train events, ONE ALS fit, exact Top20 for holdout-active users → recommendations table |
| `03_evaluate_trial.py` | One trial: Round 1 metrics from saved recommendations + prep tables → results tables. `dry_run_compare=true` recomputes and compares without writing |
| `launcher.py` | deploy (byte readback), create-jobs, specs-round1/round2, launch, status, dry-run-eval |
| `validate_repro.py` | Compares results-table rows with Round 1 `accepted.json` |
| `tests/test_lib.py` | Local tests (plain `python`), metrics/Top-K checked against the Round 1 reference code |
| `state/` | deployment.json, jobs.json, job definitions · `runs/<round>/` launch intent, run ids, timeline, comparisons |

Workspace: `/Users/<your-user>/customer_behavior_models/parallel_pipeline/` (3 notebooks + `als_parallel_lib.py` file).

## Flow (Databricks jobs, serverless env 4)
`als_parallel_trial_sweep` (outer, job 707100088725958): `prepare` (01) → `trials` = for_each over
`trial_configs` (concurrency N ≤ 5) → each iteration `run_job_task` → `als_trial_train_then_evaluate`
(inner, job 23407333518371): `train` (02) → `evaluate` (03). Evaluate depends only on its own train task,
so it starts as soon as that trial's recommendations are saved; the for_each slot is freed when evaluate ends.

## Launch Round 2 (30 trials) with concurrency N
```
P="env -u PYTHONPATH -u PYTHONHOME py -3.11"
$P launcher.py specs-round2 --out configs/round2.json          # converts evaluation_round_2.json (sqrt_after_sum -> sqrt)
$P launcher.py launch --round round2 --configs configs/round2.json --concurrency 5
$P launcher.py status --run-id <run_id printed> --outputs        # writes runs/round2/timeline.json
```
`launch` resets the outer job's for_each concurrency if it differs, saves `runs/<round>/launch_intent.json`
before submitting and refuses a second launch of the same round unless `--new-launch`. Duplicate
(split_id, round, trial_id) rows are refused by 02 and 03. `trial_configs` is passed as a job parameter
(30 Round 2 specs = 14,161 chars; a Databricks size limit on this parameter/for_each inputs was NOT tested — if run-now rejects it, launch two rounds of 15 with `--new-launch`; the outer job queues them).

### Trial spec (config_json)
Required: `trial_id`, `event_weights{view,cart,purchase}`, `half_life_days{view,cart,purchase}`, `compression`
(`none|sqrt|log1p`), `alpha`, `rank`. Optional: `candidate_id`, `label`, `purchase_half_life_exact{numerator,denominator}`,
`maxIter`(10), `regParam`(0.1), `numUserBlocks`(10), `numItemBlocks`(10), `nonnegative`(false),
`checkpointInterval`(10), `seed`(-7777456287253977377); `implicitPrefs` must be true, `coldStartStrategy` 'nan'.
Unknown keys are rejected. Stored config_json is the normalized full spec.

## Tables (`customer_behavior_data.gold`)
Prep (per split, create-only, each has `split_id`): `als_<split_id>_v1_`
- `train_events` (split_id, user_id, product_id, event_type, event_time) – 6,187,944 rows for chrono
- `holdout_targets` (split_id, user_id, event_type, product_id, event_count) – 799,759 distinct triples / 1,546,984 events
- `train_history` (split_id, user_id, product_id, purchased, event_count) – 2,290,624 pairs
- `split_metadata` (1 row: split_id, split_method, split_parameters_json, source table/version, observation window,
  **recency_reference_utc**, expected_counts_json, row counts, prep_job_run_id, created_at) – written last

Shared, append-only (key split_id, round, trial_id):
- `als_trial_recommendations` (…, user_id, rank 1–20, product_id, score FLOAT, config_sha256, train job/task run ids, created_at)
- `als_trial_train_runs` (one row/trial: config_json, run ids, started/ended, timings_json, details_json incl. factor hashes, coverage)
- `als_trial_results` long format: config_json, metric_family (binary, purchase_fixed, graded_any_interaction, extended,
  extended_graded, recommendation_mix, target_coverage, segment), panel, outcome, k, metric, value, evaluated_users,
  train/eval run ids, train/eval timings JSON, created_at – 4,061 rows per trial
- `als_trial_results_summary` one wide row/trial: headline_json (K=20 headline metrics), metrics_json (full metrics without per-user segment lists), seconds

Example: `SELECT trial_id, value FROM customer_behavior_data.gold.als_trial_results WHERE round='round2' AND metric_family='binary' AND outcome='any_interaction' AND panel='full_targets' AND k=20 AND metric='ndcg' ORDER BY value DESC`.

## Plugging in a new split (e.g. random 80/20 event-level, seed, reference 2020-04-01)
Write a new prepare notebook (e.g. `01_prepare_random_8020.py`) that writes the same four tables for a new
`split_id` (e.g. `random_8020_seed42`) with the same columns, `split_metadata.recency_reference_utc='2020-04-01T00:00:00Z'`
and its own `expected_counts_json` (train_events, train_pairs, train_users, train_items, holdout_events,
holdout_active_users). 02/03 need no change: they read everything split-dependent from those tables. Point the
outer job's `prepare` task at the new notebook (`outer_settings(..., prepare_notebook=...)`) or run it once
separately, then `launch --split-id random_8020_seed42`.

## Measured timings (validation, serverless)
prepare task 52 s (first build; skip path not yet exercised) · train task ~204 s (prep 6.6, fit 28, factor collect 4.7, exact Top20 134–136, write+readback 10) · evaluate v1 568–580 s (load 462–473 s, metrics 98 s) → evaluate v2 loader (Arrow/numpy) dry-run 96–99 s (load 7 s, metrics 87–89 s).

## Validation (round `validation_r1_repro`, initial_07 + initial_18, concurrency 2)
See `runs/validation_r1_repro/` (timeline.json, metric_comparison.json, eval_dry_runs/). Results matched Round 1
to max abs diff 1.03e-14 (binary panels; summation order of plain `sum` over users) and 0.0 for all fsum-based
extended/graded/mix panels.
