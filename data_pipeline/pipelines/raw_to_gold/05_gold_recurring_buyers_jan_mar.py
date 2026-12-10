# Databricks notebook source
# MAGIC %md
# MAGIC # 05 Gold cohort: January–March 2020 recurring buyers -> `events_jan_mar_recurring_buyers`
# MAGIC Faithful copy of `gold/recurring_buyers_jan_mar.py` (run 937833205197786; original read `gold.events_filtered`
# MAGIC VERSION AS OF 3, which is data-identical to version 0 — versions 1–3 were Predictive Optimization CLUSTER BY/OPTIMIZE).
# MAGIC
# MAGIC Keep every original Jan–Mar event for customers with a purchase in EACH of January, February and March 2020.
# MAGIC April behavior is irrelevant. UTC boundaries: `2020-01-01 <= event_time < 2020-04-01`. Excluded days restated defensively.
# MAGIC
# MAGIC Our table's **version 1** (the one the ALS models read `VERSION AS OF 1`) is a Predictive Optimization OPTIMIZE of
# MAGIC version 0 (14 files compacted to 1, no rows changed). This notebook reproduces version 0 = version 1 content.
# MAGIC
# MAGIC Parameterized: `catalog`, `gold_schema`, `filtered_table`, `cohort_table`, `cohort_source_version`, `mode`.

# COMMAND ----------
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import pipeline_config as cfg
from pyspark.sql import functions as F

params = cfg.get_params(dbutils, ["catalog", "gold_schema", "filtered_table", "cohort_table",
                                  "cohort_source_version", "mode"])
SOURCE = cfg.fq(params, "gold_schema", "filtered_table")
TARGET = cfg.fq(params, "gold_schema", "cohort_table")
COLUMNS = cfg.SILVER_COLUMNS  # ["user_id", "product_id", "event_type", "event_time"]
EXCLUDED_DATES = cfg.EXCLUDED_DATES

spark.conf.set("spark.sql.session.timeZone", "UTC")
if params["mode"] == "create_only":
    assert not spark.catalog.tableExists(TARGET), "Target exists; stop, never overwrite."
source, SOURCE_VERSION = cfg.read_pinned(spark, SOURCE, params["cohort_source_version"])
assert source.select(*COLUMNS).schema.simpleString() == (
    "struct<user_id:bigint,product_id:bigint,event_type:string,event_time:timestamp>"
)
assert source.columns == COLUMNS, "Unexpected source schema"

# COMMAND ----------
# Exclusions are restated defensively, preserving the approved source policy.
window_events = source.where(
    (F.col("event_time") >= F.lit(cfg.COHORT_START).cast("timestamp"))
    & (F.col("event_time") < F.lit(cfg.COHORT_END_EXCLUSIVE).cast("timestamp"))
    & (~F.to_date("event_time").isin(EXCLUDED_DATES))
)

# One distinct eligible row per user: purchases in all three months.
eligible_users = (
    window_events.where(F.col("event_type") == "purchase")
    .groupBy("user_id")
    .agg(F.countDistinct(F.date_trunc("month", F.col("event_time"))).alias("purchase_months"))
    .where(F.col("purchase_months") == cfg.COHORT_REQUIRED_PURCHASE_MONTHS)
    .select("user_id")
    .distinct()
)

# COMMAND ----------
# Semi join preserves source event multiplicities without multiplying rows.
cohort_events = window_events.join(eligible_users, "user_id", "left_semi").select(*COLUMNS)
if params["mode"] == "create_only":
    assert not spark.catalog.tableExists(TARGET), "Target appeared; stop."
cfg.write_delta(cohort_events, params, TARGET)
print(f"Created {TARGET} from {SOURCE} version {SOURCE_VERSION}.")

# COMMAND ----------
# Read-back audit (mirrors the original's independent SQL verification: totals, window, exclusions, 3-month rule).
saved = spark.table(TARGET)
a = saved.agg(F.count("*").alias("events"), F.countDistinct("user_id").alias("users"),
              F.countDistinct("product_id").alias("products"),
              F.countDistinct(F.struct("user_id", "product_id")).alias("user_product_pairs"),
              F.min("event_time").alias("min_time"), F.max("event_time").alias("max_time"),
              F.sum(((F.col("event_time") < F.lit(cfg.COHORT_START).cast("timestamp")) |
                     (F.col("event_time") >= F.lit(cfg.COHORT_END_EXCLUSIVE).cast("timestamp"))).cast("long")).alias("out_of_window"),
              F.sum(F.to_date("event_time").isin(EXCLUDED_DATES).cast("long")).alias("excluded_events")).first().asDict()
assert a["out_of_window"] == 0 and a["excluded_events"] == 0, a
bad_users = (saved.where(F.col("event_type") == "purchase").groupBy("user_id")
             .agg(F.countDistinct(F.date_trunc("month", "event_time")).alias("m")).where(F.col("m") != 3).count())
assert bad_users == 0, f"{bad_users} saved users did not purchase in all three months"
assert saved.select("user_id").distinct().count() == a["users"]
cells = {f'{r["month"]}|{r["event_type"]}': int(r["n"]) for r in
         saved.groupBy(F.date_format("event_time", "yyyy-MM").alias("month"), "event_type")
         .agg(F.count("*").alias("n")).collect()}
window_active_users = window_events.select("user_id").distinct().count()
exp = cfg.load_expected()["cohort"]
cfg.compare_counts("cohort",
                   {"events": a["events"], "users": a["users"], "products": a["products"],
                    "user_product_pairs": a["user_product_pairs"], "window_active_users": window_active_users,
                    **{f"cell:{k}": v for k, v in cells.items()}},
                   {"events": exp["events"], "users": exp["users"], "products": exp["products"],
                    "user_product_pairs": exp["user_product_pairs"], "window_active_users": exp["window_active_users"],
                    **{f"cell:{k}": v for k, v in exp["rows_by_utc_month_and_type"].items()}}, params)
summary = {"source": SOURCE, "source_version": SOURCE_VERSION, "table": TARGET, "timezone": "UTC",
           "start": cfg.COHORT_START, "end_exclusive": cfg.COHORT_END_EXCLUSIVE, **a,
           "window_active_users": window_active_users, "rows_by_month_and_type": cells}
print(json.dumps(summary, indent=2, default=str))
dbutils.notebook.exit(json.dumps(summary, default=str))
