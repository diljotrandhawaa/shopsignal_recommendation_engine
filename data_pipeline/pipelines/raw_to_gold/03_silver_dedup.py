# Databricks notebook source
# MAGIC %md
# MAGIC # 03 Silver dedup: remove rapid repeats -> `events_dedup`
# MAGIC Faithful copy of `silver/dedup_silver_events.py` (run 997976648499546).
# MAGIC
# MAGIC A repeat is only ever compared with the previous event of the SAME user, SAME product and SAME event type.
# MAGIC Different products, or different event types, are never compared with each other.
# MAGIC * views           -> keep if first, or if MORE than 5 seconds after the previous view (gap <= 5 s removed)
# MAGIC * carts/purchases -> keep if first, or if MORE than 10 seconds after the previous one (gap <= 10 s removed)
# MAGIC
# MAGIC "Previous" means the previous event in the original sequence (not the previous *kept* event), so a chain
# MAGIC of views 3 s apart keeps only the first. Exact same-second repeats (gap 0) are always removed.
# MAGIC
# MAGIC Parameterized: `catalog`, `silver_schema`, `silver_table`, `dedup_table`, `dedup_source_version`, `mode`.
# MAGIC The original read `silver.events` unpinned (latest); `latest` here pins the latest version at notebook start.

# COMMAND ----------
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import pipeline_config as cfg
from pyspark.sql import functions as F
from pyspark.sql.window import Window

params = cfg.get_params(dbutils, ["catalog", "silver_schema", "silver_table", "dedup_table",
                                  "dedup_source_version", "mode"])
SOURCE = cfg.fq(params, "silver_schema", "silver_table")
TARGET = cfg.fq(params, "silver_schema", "dedup_table")
VIEW_GAP = cfg.VIEW_GAP_SECONDS                   # 5
CART_PURCHASE_GAP = cfg.CART_PURCHASE_GAP_SECONDS  # 10

spark.conf.set("spark.sql.session.timeZone", "UTC")  # no effect on unix_timestamp(TIMESTAMP); set for consistency
cfg.refuse_existing(spark, params, [TARGET])
events, source_version = cfg.read_pinned(spark, SOURCE, params["dedup_source_version"])
assert events.dtypes == [("user_id", "bigint"), ("product_id", "bigint"),
                         ("event_type", "string"), ("event_time", "timestamp")], events.dtypes

# "Previous event" = the event just before this one for the same user, product and event type.
same_user_product_type = Window.partitionBy("user_id", "product_id", "event_type").orderBy("event_time")


# COMMAND ----------
# Views: keep a view if it is the user's first view of that product,
# or if more than 5 seconds have passed since their previous view of it.

views = events.filter(F.col("event_type") == "view")

views = views.withColumn("prev_time", F.lag("event_time").over(same_user_product_type))
views = views.withColumn("seconds_since_prev", F.unix_timestamp("event_time") - F.unix_timestamp("prev_time"))

views_dedup = views.filter(
    F.col("prev_time").isNull() | (F.col("seconds_since_prev") > VIEW_GAP)
)

views_dedup = views_dedup.drop("prev_time", "seconds_since_prev")


# COMMAND ----------
# Carts and purchases: keep the event if it is the first cart (or purchase) of that product by the user,
# or if more than 10 seconds have passed since their previous cart (or purchase) of it.

carts_purchases = events.filter(F.col("event_type").isin("cart", "purchase"))

carts_purchases = carts_purchases.withColumn("prev_time", F.lag("event_time").over(same_user_product_type))
carts_purchases = carts_purchases.withColumn("seconds_since_prev", F.unix_timestamp("event_time") - F.unix_timestamp("prev_time"))

carts_purchases_dedup = carts_purchases.filter(
    F.col("prev_time").isNull() | (F.col("seconds_since_prev") > CART_PURCHASE_GAP)
)

carts_purchases_dedup = carts_purchases_dedup.drop("prev_time", "seconds_since_prev")


# COMMAND ----------
# Put the two parts back together into one deduplicated table.

events_dedup = views_dedup.unionByName(carts_purchases_dedup)


# COMMAND ----------
# Save as a new Silver Delta table. create_only uses mode("error"): refuses if the table already exists.

cfg.write_delta(events_dedup, params, TARGET)


# COMMAND ----------
# Read back and compare with the recorded counts (the original was verified by an independent read-back).
saved = spark.table(TARGET)
assert saved.columns == cfg.SILVER_COLUMNS, saved.columns
types = {r["event_type"]: int(r["count"]) for r in saved.groupBy("event_type").count().collect()}
rows = sum(types.values())
exp = cfg.load_expected()["dedup"]
cfg.compare_counts("dedup", {"rows": rows, **{f"type:{k}": n for k, n in types.items()}},
                   {"rows": exp["rows"], **{f"type:{k}": n for k, n in exp["event_type_counts"].items()}}, params)
summary = {"source": SOURCE, "source_version": source_version, "target": TARGET, "rows": rows, "event_type_counts": types}
print(json.dumps(summary, indent=2))
dbutils.notebook.exit(json.dumps(summary))
