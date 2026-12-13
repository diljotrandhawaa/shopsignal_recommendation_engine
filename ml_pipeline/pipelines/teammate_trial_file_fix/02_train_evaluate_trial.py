# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
# MAGIC %md
# MAGIC # 02 Train + evaluate ONE trial and log it to MLflow
# MAGIC One trial per run/task. Reads the trial spec (default **`trials/equal_weights.json`**),
# MAGIC builds interaction strengths from the split's **training events only**
# MAGIC (event weight x exponential decay to the recency reference -> sum per user-product pair -> compression),
# MAGIC fits ALS once, makes an exact Top-20 for every holdout-active user, computes precision / recall / hit_rate /
# MAGIC ndcg / map / mrr at K 5/10/20 for view, cart, purchase and any_interaction (same definitions and denominators
# MAGIC as `models/als_random_split_80_20_jan_mar.py`), then logs ONE MLflow run (params, tags, metrics, artifacts and
# MAGIC the trained model as a pyfunc) and appends one row to `<catalog>.<work_schema>.als_mlflow_trial_results`.
# MAGIC
# MAGIC Select the JSON filename in the clearly marked TRIAL_FILE cell below.
# MAGIC This explicit selection overrides old trial widgets. Refuses a duplicate `(split_id, round, trial_id)`.

# COMMAND ----------

# MLflow must be importable. Serverless jobs get it from the job environment (resources/train_eval_job.yml);
# for an interactive run we install it once if missing and restart Python (UNTESTED on our side).
import importlib.util
import subprocess
import sys

if importlib.util.find_spec("mlflow") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "mlflow-skinny[databricks]>=2.16"])
    dbutils.library.restartPython()

# COMMAND ----------

# CHANGE ONLY THIS FILENAME TO SELECT A DIFFERENT MODEL RECIPE.
TRIAL_FILE = "trials/equal_weights.json"

# Leave blank for a single-trial file. For a combined file, enter its internal trial_id.
TRIAL_ID_IN_FILE = ""

# COMMAND ----------

import hashlib
import json
import os
import platform
import tempfile
import time

sys.path.insert(0, os.getcwd())
import mlflow
import numpy as np
import pandas as pd
import pipeline_config as cfg
import importlib
cfg = importlib.reload(cfg)  # pick up saved config edits in an existing Python session
import als_trial_lib as lib
from pyspark.ml.recommendation import ALS
from pyspark.sql import functions as F

params = cfg.get_params(dbutils, ["catalog", "work_schema", "split_id", "split_mode", "split_seed", "train_fraction",
                                  "trial_id", "trials_file", "trial_spec_json", "round", "mlflow_experiment",
                                  "register_model_name", "teammate"])
for w in ("job_run_id", "task_run_id"):
    dbutils.widgets.text(w, "")
job_run_id = dbutils.widgets.get("job_run_id") or None
task_run_id = dbutils.widgets.get("task_run_id") or None
if not lib.ID_RE.fullmatch(params["round"]):
    raise ValueError("round must match %s" % lib.ID_RE.pattern)

HERE = os.getcwd()
LIB_FILES = [os.path.join(HERE, "als_trial_lib.py"), os.path.join(HERE, "pipeline_config.py")]
spec, spec_source = cfg.load_selected_trial(TRIAL_FILE, TRIAL_ID_IN_FILE, HERE, lib)
# Explicit filename is authoritative; stale trial widgets cannot select another model.
params["trial_id"] = spec["trial_id"]
params["trials_file"] = ""
params["trial_spec_json"] = ""
print("SELECTED FILE:", spec_source)
print("SELECTED TRIAL:", spec["trial_id"])
print("SELECTED RECIPE:", json.dumps(spec, indent=2))
TRIAL_ID = spec["trial_id"]; ROUND = params["round"]
SPEC_JSON = lib.spec_json(spec); SPEC_SHA = lib.spec_sha256(spec)
CODE_SHA = lib.code_sha256(LIB_FILES)

spark.conf.set("spark.sql.session.timeZone", "UTC")
SPLIT_ID = cfg.resolve_split_id(params)
TABLES = cfg.split_tables(params, SPLIT_ID)
missing = [t for t in TABLES.values() if not spark.catalog.tableExists(t)]
if missing:
    raise RuntimeError(f"Split tables missing for {SPLIT_ID}: {missing} - run 01_prepare_random_split first")
meta = json.loads(spark.table(TABLES["split_metadata"]).first()["metadata_json"])
assert meta["split_id"] == SPLIT_ID
REF_UTC = meta["recency_reference_utc"]; EXCLUDE_SEEN = bool(meta["exclude_training_pairs"])

RESULTS = cfg.results_table(params)
spark.sql(f"""CREATE TABLE IF NOT EXISTS {RESULTS} (
    split_id STRING, round STRING, trial_id STRING, spec_json STRING, spec_sha256 STRING, teammate STRING,
    mlflow_experiment STRING, mlflow_run_id STRING, evaluated_users BIGINT,
    any_interaction_hit_rate_at_5 DOUBLE, any_interaction_hit_rate_at_10 DOUBLE, any_interaction_hit_rate_at_20 DOUBLE,
    any_interaction_precision_at_20 DOUBLE, any_interaction_recall_at_20 DOUBLE, any_interaction_ndcg_at_20 DOUBLE,
    purchase_hit_rate_at_20 DOUBLE, metrics_json STRING, timings_json STRING, code_sha256 STRING,
    job_run_id STRING, created_at TIMESTAMP) USING DELTA
    COMMENT 'One row per (split_id, round, trial_id) trained+evaluated by pipelines/train_eval_mlflow'""")


def already_done():
    return spark.table(RESULTS).where((F.col("split_id") == SPLIT_ID) & (F.col("round") == ROUND)
                                      & (F.col("trial_id") == TRIAL_ID)).count()


if already_done():
    raise RuntimeError(f"Refusing: {RESULTS} already has ({SPLIT_ID}, {ROUND}, {TRIAL_ID}). Use a new round label.")
CURRENT_USER = spark.sql("SELECT current_user()").first()[0]
EXPERIMENT = cfg.resolve_experiment(params, CURRENT_USER)
timings = {}; started = time.perf_counter()
print(json.dumps({"split_id": SPLIT_ID, "round": ROUND, "trial_id": TRIAL_ID, "spec_source": spec_source, "spec": spec,
                  "recency_reference_utc": REF_UTC, "exclude_training_pairs": EXCLUDE_SEEN, "experiment": EXPERIMENT,
                  "code_sha256": CODE_SHA}, indent=2))

# COMMAND ----------

# Strengths from TRAIN events only (reference formula) + one ALS fit.
t = time.perf_counter()
train = spark.table(TABLES["train_events"]).where(F.col("split_id") == SPLIT_ID).select("user_id", "product_id", "event_type", "event_time")
pairs = lib.build_interaction_strengths(train, spec, REF_UTC)
strength = pairs.agg(F.count("*").alias("pairs"), F.min("interaction_strength").alias("min"),
                     F.max("interaction_strength").alias("max"), F.avg("interaction_strength").alias("mean"),
                     F.sum(F.when(F.col("interaction_strength") <= 0, 1).otherwise(0)).alias("nonpositive")).first().asDict()
assert strength["nonpositive"] == 0, "Non-positive interaction strength"
assert strength["pairs"] == meta["split_counts"]["train_pairs"], (strength, meta["split_counts"])
timings["strength_seconds"] = time.perf_counter() - t

t = time.perf_counter()
ALS_PARAMS = lib.als_params(spec)
estimator = ALS(userCol="user_id", itemCol="product_id", ratingCol="interaction_strength", **ALS_PARAMS)
effective = {p.name: v for p, v in estimator.extractParamMap().items()}
for key, value in ALS_PARAMS.items():
    assert effective[key] == value, "ALS did not accept " + key
model = estimator.fit(pairs.selectExpr("CAST(user_id AS INT) user_id", "CAST(product_id AS INT) product_id",
                                       "interaction_strength"))
timings["fit_seconds"] = time.perf_counter() - t

# COMMAND ----------

# Exact Top-20 (collect factors, numpy dot product; native recommendForAllUsers is blocked on serverless).
t = time.perf_counter()
rank = spec["rank"]
uids, U = lib.factor_arrays([(r.id, r.features) for r in model.userFactors.collect()], rank)
vids, V = lib.factor_arrays([(r.id, r.features) for r in model.itemFactors.collect()], rank)
hp = spark.table(TABLES["train_history"]).where(F.col("split_id") == SPLIT_ID).select("user_id", "product_id").toPandas()
history = lib.group_sets(hp["user_id"].to_numpy(np.int64), hp["product_id"].to_numpy(np.int64))
tp = (spark.table(TABLES["holdout_targets"]).where(F.col("split_id") == SPLIT_ID)
      .select("event_type", "user_id", "product_id").toPandas())
by_event = {e: lib.group_sets(tp.loc[tp["event_type"] == e, "user_id"].to_numpy(np.int64),
                              tp.loc[tp["event_type"] == e, "product_id"].to_numpy(np.int64)) for e in lib.EVENTS}
holdout_users = set().union(*[set(v) for v in by_event.values()])
users = holdout_users & set(history)          # reference: holdout users that have training events
assert set(history) == set(uids.tolist()), "training users != users with factors"
del hp, tp
timings["load_seconds"] = time.perf_counter() - t

t = time.perf_counter()
selected, top_ids, top_scores = lib.recommend(U, uids, V, vids, users, history, k=lib.TOP_K, exclude_seen=EXCLUDE_SEEN)
recs = {int(u): top_ids[i].tolist() for i, u in enumerate(selected)}
timings["recommendation_seconds"] = time.perf_counter() - t

t = time.perf_counter()
catalog = set(vids.tolist())
targets = lib.build_targets(by_event, users)
metrics = lib.evaluate_rankings(recs, targets, lib.KS, catalog)
unique = len(np.unique(top_ids))
coverage = {"recommended_users": len(recs), "unique_recommended_products": unique,
            "catalog_products": len(catalog), "catalog_fraction": unique / len(catalog)}
users_info = {"with_holdout_events": len(holdout_users), "evaluated": len(users),
              "holdout_only_not_scorable": len(holdout_users - set(history))}
timings["evaluation_seconds"] = time.perf_counter() - t
print(json.dumps({"users": users_info, "coverage": coverage,
                  "any_interaction_at_k": metrics["any_interaction"]["at_k"]}, indent=2))

# COMMAND ----------

# MLflow: one run per trial (params, tags, metrics, artifacts, pyfunc model).
mlflow.set_experiment(EXPERIMENT)
tags = {"split_id": SPLIT_ID, "split_mode": meta["split_mode"], "split_seed": str(meta["split_seed"]),
        "train_fraction": str(meta["train_fraction"]), "split_train_fingerprint": str(meta["train_fingerprint"]),
        "recency_reference_utc": REF_UTC, "exclude_training_pairs": str(EXCLUDE_SEEN).lower(),
        "input_table": meta["source_table"], "input_table_version": str(meta["source_version"]),
        "input_row_count": str(meta["source_counts"]["events"]), "trial_id": TRIAL_ID, "round": ROUND,
        "teammate": params["teammate"], "code_sha256": CODE_SHA, "spec_sha256": SPEC_SHA, "spec_source": spec_source,
        "spark_version": spark.version, "python_version": platform.python_version(),
        "job_run_id": str(job_run_id), "task_run_id": str(task_run_id), "pipeline": "pipelines/train_eval_mlflow"}
try:
    tags["workspace_url"] = spark.conf.get("spark.databricks.workspaceUrl")
except Exception:  # noqa: BLE001 - not always readable on serverless
    pass
sample_users = [int(u) for u in selected[:100]]
with mlflow.start_run(run_name=f"{ROUND}-{TRIAL_ID}") as run:
    mlflow.set_tags(tags)
    mlflow.log_params({**lib.flatten_params(spec), "top_k": lib.TOP_K, "eval_ks": "5,10,20"})
    mlflow.log_metrics(lib.mlflow_metrics(metrics))
    mlflow.log_metrics({"coverage.unique_recommended_products": float(unique), "coverage.catalog_fraction": coverage["catalog_fraction"],
                        "users.evaluated": float(len(users)), "train.pairs": float(strength["pairs"]),
                        **{"timing." + k: float(v) for k, v in timings.items()}})
    mlflow.log_dict(json.loads(SPEC_JSON), "spec/normalized_spec.json")
    mlflow.log_dict({"metrics": metrics, "coverage": coverage, "users": users_info, "training_strengths": strength,
                     "effective_als_parameters": {k: effective[k] for k in ALS_PARAMS}, "timings": timings}, "metrics/metrics.json")
    mlflow.log_dict(meta, "split/split_metadata.json")
    mlflow.log_dict({"user_ids": sample_users, "product_ids": [recs[u] for u in sample_users],
                     "scores": [top_scores[i].tolist() for i in range(len(sample_users))]}, "recommendations/sample_100_users.json")
    # Model: factors + training history in one .npz, served by lib.ALSTopKModel (same exact Top-K).
    tmp = tempfile.mkdtemp()
    arrays = lib.save_model_arrays(os.path.join(tmp, "als_arrays.npz"), uids, U, vids, V, history)
    local = lib.ALSTopKModel(default_exclude_seen=EXCLUDE_SEEN); local._load(arrays)
    example = pd.DataFrame({"user_id": np.array(sample_users[:3], dtype=np.int64)})
    out = local.predict(None, example)
    assert out.groupby("user_id")["product_id"].apply(list).to_dict() == {u: recs[u] for u in sample_users[:3]}, \
        "pyfunc wrapper disagrees with the evaluated recommendations"
    signature = lib.model_signature(default_exclude_seen=EXCLUDE_SEEN)
    name_kw = {"name": "model"} if int(mlflow.__version__.split(".")[0]) >= 3 else {"artifact_path": "model"}
    model_info = mlflow.pyfunc.log_model(
        python_model=lib.ALSTopKModel(default_exclude_seen=EXCLUDE_SEEN), artifacts={"als_arrays": arrays},
        code_paths=[os.path.join(HERE, "als_trial_lib.py")], input_example=example, signature=signature,
        pip_requirements=[f"numpy=={np.__version__}", f"pandas=={pd.__version__}"], **name_kw)
    if params["register_model_name"]:  # optional Unity Catalog registration (off by default)
        mlflow.set_registry_uri("databricks-uc")
        mlflow.register_model(model_info.model_uri, params["register_model_name"])
    RUN_ID = run.info.run_id

# COMMAND ----------

# Results row (refuse a concurrent duplicate right before writing).
if already_done():
    mlflow.tracking.MlflowClient().set_tag(RUN_ID, "duplicate_refused", "true")
    raise RuntimeError(f"Concurrent duplicate for ({SPLIT_ID}, {ROUND}, {TRIAL_ID}); MLflow run {RUN_ID} was logged but no row written.")
a = metrics["any_interaction"]["at_k"]
timings["notebook_wall_seconds"] = time.perf_counter() - started
row = (SPLIT_ID, ROUND, TRIAL_ID, SPEC_JSON, SPEC_SHA, params["teammate"], EXPERIMENT, RUN_ID, len(users),
       a["5"]["hit_rate"], a["10"]["hit_rate"], a["20"]["hit_rate"], a["20"]["precision"], a["20"]["recall"], a["20"]["ndcg"],
       metrics["purchase"]["at_k"]["20"]["hit_rate"], json.dumps(metrics, allow_nan=False), json.dumps(timings),
       CODE_SHA, str(job_run_id))
schema = ("split_id STRING, round STRING, trial_id STRING, spec_json STRING, spec_sha256 STRING, teammate STRING, "
          "mlflow_experiment STRING, mlflow_run_id STRING, evaluated_users BIGINT, any_interaction_hit_rate_at_5 DOUBLE, "
          "any_interaction_hit_rate_at_10 DOUBLE, any_interaction_hit_rate_at_20 DOUBLE, any_interaction_precision_at_20 DOUBLE, "
          "any_interaction_recall_at_20 DOUBLE, any_interaction_ndcg_at_20 DOUBLE, purchase_hit_rate_at_20 DOUBLE, "
          "metrics_json STRING, timings_json STRING, code_sha256 STRING, job_run_id STRING")
spark.createDataFrame([row], schema).withColumn("created_at", F.current_timestamp()).write.format("delta").mode("append").saveAsTable(RESULTS)
assert already_done() == 1
result = {"status": "completed", "split_id": SPLIT_ID, "round": ROUND, "trial_id": TRIAL_ID, "mlflow_run_id": RUN_ID,
          "experiment": EXPERIMENT, "any_interaction_hit_rate": {k: a[k]["hit_rate"] for k in a}, "timings": timings}
print(json.dumps(result, indent=2))

# COMMAND ----------

dbutils.notebook.exit(json.dumps(result))