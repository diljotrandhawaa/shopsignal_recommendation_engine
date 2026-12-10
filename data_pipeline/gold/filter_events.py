# Databricks notebook source
# Approved one-time create-only execution; source frozen to Delta version 0.
# Source Silver and existing Gold summary tables are never modified.

from pyspark.sql import functions as F

spark.conf.set("spark.sql.session.timeZone", "UTC")

# Approved excluded whole UTC dates, for every event type.
excluded_dates = [
    "2019-11-15",
    "2020-01-02",
    "2020-04-20",
    "2020-04-21",
]

events = (
    spark.read.option("versionAsOf", 0)
    .table("customer_behavior_data.silver.events_dedup")
)

# Exclude every event type on those dates; keep the original four columns.
filtered_events = events.filter(
    ~F.to_date("event_time").cast("string").isin(excluded_dates)
)

# New separate Delta table only; fail rather than replace an existing target.
filtered_events.write.format("delta").mode("error").saveAsTable(
    "customer_behavior_data.gold.events_filtered"
)
