# Databricks notebook source
# MAGIC %md
# MAGIC # Independent January–March recurring buyers
# MAGIC Keep every original Jan–Mar event for customers with a purchase in EACH
# MAGIC January, February and March 2020. April behavior is irrelevant.
# MAGIC Frozen filtered source; UTC boundaries; separate, create-only Delta target.

# COMMAND ----------
from pyspark.sql import functions as F

SOURCE = "customer_behavior_data.gold.events_filtered"
SOURCE_VERSION = 3
TARGET = "customer_behavior_data.gold.events_jan_mar_recurring_buyers"
COLUMNS = ["user_id", "product_id", "event_type", "event_time"]
EXCLUDED_DATES = ["2019-11-15", "2020-01-02", "2020-04-20", "2020-04-21"]

spark.conf.set("spark.sql.session.timeZone", "UTC")
assert not spark.catalog.tableExists(TARGET), "Target exists; stop, never overwrite."
source = spark.read.option("versionAsOf", SOURCE_VERSION).table(SOURCE)
assert source.select(*COLUMNS).schema.simpleString() == (
    "struct<user_id:bigint,product_id:bigint,event_type:string,event_time:timestamp>"
)
assert source.columns == COLUMNS, "Unexpected source schema"

# COMMAND ----------
# Exclusions are restated defensively, preserving the approved source policy.
window_events = source.where(
    (F.col("event_time") >= F.lit("2020-01-01").cast("timestamp"))
    & (F.col("event_time") < F.lit("2020-04-01").cast("timestamp"))
    & (~F.to_date("event_time").isin(EXCLUDED_DATES))
)

# One distinct eligible row per user: purchases in all three months.
eligible_users = (
    window_events.where(F.col("event_type") == "purchase")
    .groupBy("user_id")
    .agg(F.countDistinct(F.date_trunc("month", F.col("event_time"))).alias("purchase_months"))
    .where(F.col("purchase_months") == 3)
    .select("user_id")
    .distinct()
)

# COMMAND ----------
# Semi join preserves source event multiplicities without multiplying rows.
cohort_events = window_events.join(eligible_users, "user_id", "left_semi").select(*COLUMNS)
assert not spark.catalog.tableExists(TARGET), "Target appeared; stop."
cohort_events.write.format("delta").mode("error").saveAsTable(TARGET)
print(f"Created {TARGET} from {SOURCE} version {SOURCE_VERSION}. Independent SQL verification follows.")
