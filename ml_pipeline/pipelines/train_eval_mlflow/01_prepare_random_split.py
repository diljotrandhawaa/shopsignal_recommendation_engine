# Databricks notebook source
# MAGIC %md
# MAGIC # 01 Prepare the random 80/20 split (run ONCE per split)
# MAGIC Reads the Gold table from `pipelines/raw_to_gold` (`<catalog>.gold.events_jan_mar_recurring_buyers`), checks it,
# MAGIC splits every event into training (80 %) or holdout (20 %), and writes four create-only tables under
# MAGIC `<catalog>.<work_schema>` named `als_<split_id>_v1_<kind>`:
# MAGIC
# MAGIC | kind | content |
# MAGIC |---|---|
# MAGIC | `train_events` | the training events (split_id, user_id, product_id, event_type, event_time) |
# MAGIC | `holdout_targets` | held-out (event_type, user_id, product_id, event_count) - what we try to recover |
# MAGIC | `train_history` | per (user, product) training counts + purchased flag (= "seen products") |
# MAGIC | `split_metadata` | one row: split parameters, source version, counts, fingerprint |
# MAGIC
# MAGIC **How an event is assigned (copied from `models/als_random_split_80_20_jan_mar.py`, `split_column`).**
# MAGIC `bucket = pmod(xxhash64(seed, user_id, product_id, event_type, event_time), 1,000,000)`; the event goes to training
# MAGIC when `bucket < round(train_fraction * 1,000,000)` (= 800,000). The pair mode hashes only `(seed, user_id, product_id)`,
# MAGIC so all events of a pair land on one side. This is **not** `randomSplit`/`rand(seed)`: it is a pure function of each
# MAGIC row's values and types, independent of row order, partitioning, cluster size or workspace. Same table content +
# MAGIC same column types (BIGINT ids, TIMESTAMP time; the seed literal is an INT) => the identical split anywhere.
# MAGIC (Identical duplicate events hash identically, so they always land on the same side.)
# MAGIC
# MAGIC Parameters: `catalog`, `gold_schema`, `input_table`, `work_schema`, `split_id`, `split_mode`, `split_seed`,
# MAGIC `train_fraction`, `recency_reference_utc`, `exclude_training_pairs`, `mode` (create_only | overwrite).

# COMMAND ----------
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import pipeline_config as cfg
import als_trial_lib as lib
from pyspark.sql import functions as F

params = cfg.get_params(dbutils, ["catalog", "gold_schema", "input_table", "work_schema", "split_id", "split_mode",
                                  "split_seed", "train_fraction", "recency_reference_utc", "exclude_training_pairs", "mode"])
SPLIT_ID = cfg.resolve_split_id(params)
SEED = int(params["split_seed"])          # Python int -> INT literal in xxhash64, exactly like the reference
FRACTION = float(params["train_fraction"])
SOURCE = cfg.input_table(params)
TABLES = cfg.split_tables(params, SPLIT_ID)
spark.conf.set("spark.sql.session.timeZone", "UTC")
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {params['catalog']}.{params['work_schema']}")
existing = [t for t in TABLES.values() if spark.catalog.tableExists(t)]
print(json.dumps({"split_id": SPLIT_ID, "source": SOURCE, "tables": TABLES}, indent=2))
if existing and params["mode"] == "create_only":
    # A second job run on the same split (new trials) must not rebuild it: skip ONLY when all four tables exist
    # and the stored parameters match exactly; anything else is refused (never overwritten).
    same = False
    if len(existing) == len(TABLES):
        old = json.loads(spark.table(TABLES["split_metadata"]).first()["metadata_json"])
        same = (old["split_mode"], old["split_seed"], old["train_fraction"], old["recency_reference_utc"],
                old["exclude_training_pairs"], old["source_table"]) == (
                params["split_mode"], SEED, FRACTION, params["recency_reference_utc"],
                params["exclude_training_pairs"].lower() == "true", SOURCE)
    if not same:
        raise RuntimeError(f"Refusing: split tables exist but are incomplete or were made with other parameters "
                           f"(mode=create_only): {existing}. Pick another split_id or use mode=overwrite.")
    print(f"Split {SPLIT_ID} already prepared with identical parameters - skipping (nothing written).")
    dbutils.notebook.exit(json.dumps({"status": "already_prepared", "split_id": SPLIT_ID}))

# COMMAND ----------
# Load and validate the source (pinned to the latest version at notebook start).
version = int(spark.sql(f"DESCRIBE HISTORY {SOURCE} LIMIT 1").first()["version"])
events = spark.read.option("versionAsOf", version).table(SOURCE).select("user_id", "product_id", "event_type", "event_time")
# Column TYPES matter for the hash: an INT user_id hashes differently from a BIGINT one.
assert events.schema.simpleString() == "struct<user_id:bigint,product_id:bigint,event_type:string,event_time:timestamp>", \
    f"Unexpected source schema {events.schema.simpleString()} - the split would not match ours"
bad = F.col("event_time").isNull() | ~F.col("event_type").isin(*lib.EVENTS)
for col in ("user_id", "product_id"):  # ALS needs INT ids (reference check)
    bad = bad | F.col(col).isNull() | ~F.col(col).between(-2147483648, 2147483647)
bad = bad | (F.col("event_time") < F.lit(cfg.OBSERVATION_START_UTC).cast("timestamp"))
bad = bad | (F.col("event_time") >= F.lit(cfg.OBSERVATION_END_EXCLUSIVE_UTC).cast("timestamp"))
assert not events.where(bad).limit(1).count(), "Invalid IDs, event type or time in source"
source_counts = events.agg(F.count("*").alias("events"), F.countDistinct("user_id").alias("users"),
                           F.countDistinct("user_id", "product_id").alias("pairs")).first().asDict()
cfg.compare_counts("source", source_counts, cfg.EXPECTED_SOURCE)

# COMMAND ----------
# Split (reference split_column) and write the four tables.
tagged = events.withColumn("is_train", lib.split_column(params["split_mode"], SEED, FRACTION))
train = tagged.where(F.col("is_train")).drop("is_train")
holdout = tagged.where(~F.col("is_train")).drop("is_train")
write_mode = "error" if params["mode"] == "create_only" else "overwrite"


def save(df, kind):
    w = df.write.format("delta").mode(write_mode)
    if write_mode == "overwrite":
        w = w.option("overwriteSchema", "true")
    w.saveAsTable(TABLES[kind])


save(train.select(F.lit(SPLIT_ID).alias("split_id"), "user_id", "product_id", "event_type", "event_time"), "train_events")
save(holdout.groupBy("event_type", "user_id", "product_id").agg(F.count("*").alias("event_count"))
     .select(F.lit(SPLIT_ID).alias("split_id"), "event_type", "user_id", "product_id", "event_count"), "holdout_targets")
save(train.groupBy("user_id", "product_id").agg(
        *[F.sum(F.when(F.col("event_type") == e, 1).otherwise(0)).alias(e + "_count") for e in lib.EVENTS])
     .withColumn("purchased", F.col("purchase_count") > 0)
     .select(F.lit(SPLIT_ID).alias("split_id"), "user_id", "product_id", "view_count", "cart_count", "purchase_count", "purchased"),
     "train_history")

# COMMAND ----------
# Read back + summary (reference split_summary) + fingerprint, then the metadata row.
tr = spark.table(TABLES["train_events"]); ho = spark.table(TABLES["holdout_targets"]); hi = spark.table(TABLES["train_history"])


def stats(df, n_events):
    return df.agg(n_events.alias("events"), F.countDistinct("user_id", "product_id").alias("pairs"),
                  F.countDistinct("user_id").alias("users"), F.countDistinct("product_id").alias("products")).first().asDict()


t = stats(tr, F.count("*")); h = stats(ho, F.sum("event_count"))
assert t["events"] + h["events"] == source_counts["events"], "split events do not sum to the source"
assert hi.count() == t["pairs"]
overlap = hi.select("user_id", "product_id").join(ho.select("user_id", "product_id").distinct(), ["user_id", "product_id"]).count()
if params["split_mode"] == "random_customer_product_pair":
    assert overlap == 0, "A pair appears on both sides of the split"
evaluated = ho.select("user_id").distinct().join(hi.select("user_id").distinct(), "user_id").count()
# Order-independent fingerprint of the training side: teammates can compare it to check identical splits.
fingerprint = tr.agg(F.sum(F.pmod(F.xxhash64("user_id", "product_id", "event_type", "event_time"), F.lit(1000000007)))
                     .alias("f")).first()["f"]
split_counts = {"train_events": t["events"], "train_pairs": t["pairs"], "train_users": t["users"],
                "train_products": t["products"], "holdout_events": h["events"], "holdout_pairs": h["pairs"],
                "holdout_users": h["users"], "holdout_products": h["products"],
                "holdout_pairs_also_in_train": overlap, "evaluated_users": evaluated}
if cfg.is_reference_split(params):
    cfg.compare_counts("split", split_counts, cfg.EXPECTED_SPLIT)
else:
    print("NOTE: non-reference split parameters; no recorded counts to compare against.")
metadata = {
    "split_id": SPLIT_ID, "split_mode": params["split_mode"], "split_seed": SEED, "train_fraction": FRACTION,
    "hash_buckets": lib.HASH_BUCKETS,
    "assignment": "pmod(xxhash64(INT seed, user_id, product_id%s), %d) < %d -> train" % (
        ", event_type, event_time" if params["split_mode"] == "random_event" else "", lib.HASH_BUCKETS,
        int(round(FRACTION * lib.HASH_BUCKETS))),
    "recency_reference_utc": params["recency_reference_utc"],
    "exclude_training_pairs": params["exclude_training_pairs"].lower() == "true",
    "source_table": SOURCE, "source_version": version, "source_counts": source_counts, "split_counts": split_counts,
    "train_fingerprint": int(fingerprint), "spark_version": spark.version, "layout_version": cfg.SPLIT_LAYOUT_VERSION,
}
(spark.createDataFrame([(SPLIT_ID, json.dumps(metadata, sort_keys=True))], "split_id STRING, metadata_json STRING")
     .withColumn("created_at", F.current_timestamp())
     .write.format("delta").mode(write_mode).saveAsTable(TABLES["split_metadata"]))
assert spark.table(TABLES["split_metadata"]).count() == 1
print(json.dumps(metadata, indent=2, default=str))

# COMMAND ----------
dbutils.notebook.exit(json.dumps(metadata, default=str))
