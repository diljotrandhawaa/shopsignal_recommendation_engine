# Databricks notebook source
# MAGIC %md
# MAGIC # 04 Gold filter: drop four anomalous UTC days -> `events_filtered`
# MAGIC Faithful copy of `gold/filter_events.py` (run 274021404222530; original read `silver.events_dedup` VERSION AS OF 0).
# MAGIC Excludes **every event type** on the whole UTC days 2019-11-15, 2020-01-02, 2020-04-20, 2020-04-21;
# MAGIC keeps the original four columns unchanged.
# MAGIC
# MAGIC Parameterized: `catalog`, `silver_schema`, `dedup_table`, `gold_schema`, `filtered_table`, `filter_source_version`, `mode`.

# COMMAND ----------
import json
import os
import sys

sys.path.insert(0, os.getcwd())
import pipeline_config as cfg
from pyspark.sql import functions as F

params = cfg.get_params(dbutils, ["catalog", "silver_schema", "dedup_table", "gold_schema", "filtered_table",
                                  "filter_source_version", "mode"])
SOURCE = cfg.fq(params, "silver_schema", "dedup_table")
TARGET = cfg.fq(params, "gold_schema", "filtered_table")

spark.conf.set("spark.sql.session.timeZone", "UTC")

# Approved excluded whole UTC dates, for every event type.
excluded_dates = cfg.EXCLUDED_DATES  # ["2019-11-15", "2020-01-02", "2020-04-20", "2020-04-21"]

cfg.refuse_existing(spark, params, [TARGET])
events, source_version = cfg.read_pinned(spark, SOURCE, params["filter_source_version"])
assert events.columns == cfg.SILVER_COLUMNS, events.columns

# Exclude every event type on those dates; keep the original four columns.
filtered_events = events.filter(
    ~F.to_date("event_time").cast("string").isin(excluded_dates)
)

# COMMAND ----------
# New separate Delta table only; create_only fails rather than replace an existing target.
spark.sql(f"CREATE SCHEMA IF NOT EXISTS {params['catalog']}.{params['gold_schema']}")  # gold schema already existed in ours
cfg.write_delta(filtered_events, params, TARGET)

# COMMAND ----------
# Read back: totals, conservation and zero excluded-day events (the original's independent SQL checks).
saved = spark.table(TARGET)
assert saved.schema == events.schema, "schema changed"
source_rows = events.count()
rows = saved.count()
excluded_left = saved.where(F.to_date("event_time").cast("string").isin(excluded_dates)).count()
assert excluded_left == 0, f"{excluded_left} events remain on excluded days"
removed_by_day = {r["d"]: int(r["n"]) for r in
                  events.where(F.to_date("event_time").cast("string").isin(excluded_dates))
                  .groupBy(F.to_date("event_time").cast("string").alias("d")).agg(F.count("*").alias("n")).collect()}
assert source_rows - rows == sum(removed_by_day.values()), "row conservation failed"
exp = cfg.load_expected()["filtered"]
cfg.compare_counts("filtered",
                   {"source_rows": source_rows, "rows": rows, "removed_rows": source_rows - rows,
                    **{f"removed:{d}": n for d, n in removed_by_day.items()}},
                   {"source_rows": exp["source_rows"], "rows": exp["rows"], "removed_rows": exp["removed_rows"],
                    **{f"removed:{d}": n for d, n in exp["removed_by_utc_day"].items()}}, params)
summary = {"source": SOURCE, "source_version": source_version, "target": TARGET, "source_rows": source_rows,
           "rows": rows, "removed_by_utc_day": removed_by_day, "excluded_utc_dates": excluded_dates}
print(json.dumps(summary, indent=2))
dbutils.notebook.exit(json.dumps(summary))
