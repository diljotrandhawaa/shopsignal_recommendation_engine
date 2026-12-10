# Databricks notebook source
"""Silver events: user_id, product_id, event_type, event_time from seven Bronze tables.

Contract (user-specified):
- Keep only event_time, event_type, product_id, user_id; other Bronze columns are not carried.
- user_id, product_id -> BIGINT (64-bit integer); event_time -> TIMESTAMP (UTC); event_type stays STRING.
- One combined Silver table: customer_behavior_data.silver.events.
- Bronze is read at frozen Delta versions and never modified. No deduplication: potential duplicates are only REPORTED.
- A row is rejected only if a conversion would fail or produce NULL, or event_type is outside the observed
  vocabulary {view, cart, purchase}. Rejected rows (if any) go to silver.events_rejected with a reason; none are silently dropped.
- Existing targets are refused (create-only), never overwritten.
"""
import json
from datetime import datetime, timezone
from functools import reduce
from pyspark.sql import functions as F

CATALOG = "customer_behavior_data"
MONTHS = ["2019_oct", "2019_nov", "2019_dec", "2020_jan", "2020_feb", "2020_mar", "2020_apr"]
BRONZE = [f"{CATALOG}.bronze.events_{m}" for m in MONTHS]
SILVER = f"{CATALOG}.silver.events"
REJECTS = f"{CATALOG}.silver.events_rejected"
EXPECTED_TYPES = ["view", "cart", "purchase"]
EXPECTED_BRONZE_ROWS = [42448764, 67501979, 67542878, 55967041, 55318565, 56341241, 66589268]
REPORT_BASE = f"/Volumes/{CATALOG}/default/{CATALOG}/silver_load"
SILVER_COLUMNS = ["user_id", "product_id", "event_type", "event_time"]
TS_PATTERN = r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2} UTC$"
ID_PATTERN = r"^[1-9][0-9]{0,17}$"  # positive integer, no sign/space/decimal; 18 digits always fits BIGINT


def convert(df):
    """Add typed columns plus one reject reason (NULL = valid). Raw strings kept only for rejects."""
    # try_to_timestamp returns NULL (instead of raising under ANSI mode) for impossible dates such as Feb 30.
    ts = F.try_to_timestamp(F.regexp_replace(F.col("event_time"), " UTC$", ""), F.lit("yyyy-MM-dd HH:mm:ss"))
    out = (df.select("event_time", "event_type", "product_id", "user_id")
             .withColumn("user_id_int", F.expr("try_cast(user_id AS BIGINT)"))
             .withColumn("product_id_int", F.expr("try_cast(product_id AS BIGINT)"))
             .withColumn("event_time_ts", F.when(F.col("event_time").rlike(TS_PATTERN), ts)))
    reason = (F.when(F.col("user_id").isNull(), F.lit("user_id missing"))
               .when(~F.col("user_id").rlike(ID_PATTERN) | F.col("user_id_int").isNull(), F.lit("user_id not a positive integer"))
               .when(F.col("product_id").isNull(), F.lit("product_id missing"))
               .when(~F.col("product_id").rlike(ID_PATTERN) | F.col("product_id_int").isNull(), F.lit("product_id not a positive integer"))
               .when(F.col("event_time").isNull(), F.lit("event_time missing"))
               .when(F.col("event_time_ts").isNull(), F.lit("event_time not a valid 'yyyy-MM-dd HH:mm:ss UTC' timestamp"))
               .when(F.col("event_type").isNull(), F.lit("event_type missing"))
               .when(~F.col("event_type").isin(EXPECTED_TYPES), F.lit("unexpected event_type")))
    return out.withColumn("reject_reason", reason)


def to_silver(converted):
    return converted.where(F.col("reject_reason").isNull()).select(
        F.col("user_id_int").alias("user_id"), F.col("product_id_int").alias("product_id"),
        F.col("event_type"), F.col("event_time_ts").alias("event_time"))


def duplicate_groups(df, columns):
    return df.groupBy(*columns).agg(F.count(F.lit(1)).alias("copies")).where(F.col("copies") > 1)


def duplicate_summary(g):
    r = g.agg(F.count("*").alias("groups"), F.coalesce(F.sum("copies"), F.lit(0)).alias("rows"),
              F.coalesce(F.sum(F.col("copies") - 1), F.lit(0)).alias("surplus"), F.max("copies").alias("max_copies")).first()
    return {"duplicate_groups": int(r["groups"]), "rows_in_duplicate_groups": int(r["rows"]),
            "surplus_copies": int(r["surplus"]), "max_copies": r["max_copies"]}


# COMMAND ----------
def run_fixtures(spark):
    schema = "event_time STRING, event_type STRING, product_id STRING, category_id STRING, category_code STRING, brand STRING, price STRING, user_id STRING, user_session STRING"
    good = ("2019-10-01 00:00:00 UTC", "view", "1003461", "1", None, None, "1.0", "541312140", "s")
    rows = [good, good,
            ("2020-02-29 23:59:59 UTC", "purchase", "100234250", "1", None, None, "0", "649775983", "s"),
            ("2019-10-01 00:00:00 UTC", "view", "12.5", "1", None, None, "1", "5", "s"),
            ("2019-10-01 00:00:00 UTC", "view", "7", "1", None, None, "1", "-3", "s"),
            ("2019-10-01 00:00:00 UTC", "view", "7", "1", None, None, "1", "99999999999999999999", "s"),
            ("2019-02-30 00:00:00 UTC", "view", "7", "1", None, None, "1", "5", "s"),
            ("2019-10-01T00:00:00Z", "view", "7", "1", None, None, "1", "5", "s"),
            (None, "view", "7", "1", None, None, "1", "5", "s"),
            ("2019-10-01 00:00:00 UTC", "refund", "7", "1", None, None, "1", "5", "s"),
            ("2019-10-01 00:00:00 UTC", "view", None, "1", None, None, "1", "5", "s")]
    c = convert(spark.createDataFrame(rows, schema))
    reasons = {r["reject_reason"]: r["n"] for r in c.groupBy("reject_reason").agg(F.count("*").alias("n")).collect()}
    expected = {None: 3, "product_id not a positive integer": 1, "user_id not a positive integer": 2,
                "event_time not a valid 'yyyy-MM-dd HH:mm:ss UTC' timestamp": 2, "event_time missing": 1,
                "unexpected event_type": 1, "product_id missing": 1}
    assert reasons == expected, reasons
    s = to_silver(c)
    types = dict(s.dtypes)
    assert s.columns == SILVER_COLUMNS and types == {"user_id": "bigint", "product_id": "bigint", "event_type": "string", "event_time": "timestamp"}, types
    first = s.orderBy("event_time").first()
    assert first["user_id"] == 541312140 and first["product_id"] == 1003461
    assert str(first["event_time"]) == "2019-10-01 00:00:00", first["event_time"]
    assert s.where(F.col("user_id").isNull() | F.col("product_id").isNull() | F.col("event_time").isNull()).count() == 0
    d = duplicate_summary(duplicate_groups(s, SILVER_COLUMNS))
    assert (d["duplicate_groups"], d["rows_in_duplicate_groups"], d["surplus_copies"]) == (1, 2, 1), d
    print("PASS fixtures: positive-integer IDs, strict UTC timestamps (incl. leap day, invalid Feb 30, ISO form rejected), "
          "event-type vocabulary, missing values, BIGINT overflow, schema/types, duplicate counting.")
    return {"status": "FIXTURES_PASSED", "production_io": False}


# COMMAND ----------
def run_full(spark, dbutils):
    started = datetime.now(timezone.utc)
    tag = started.strftime("%Y%m%dT%H%M%SZ")
    out = f"{REPORT_BASE}/{tag}"
    def save(name, obj):
        dbutils.fs.put(f"{out}/{name}", json.dumps(obj, indent=2, default=str), True)

    for t in (SILVER, REJECTS):
        if spark.catalog.tableExists(t):
            raise RuntimeError(f"Refusing to overwrite existing table {t}")
    versions = {t: int(spark.sql(f"DESCRIBE HISTORY {t} LIMIT 1").first()["version"]) for t in BRONZE}
    def bronze(t):
        return spark.read.option("versionAsOf", versions[t]).table(t)

    # Pass 1: per-Bronze row counts and reject counts by reason (one scan).
    per = (reduce(lambda a, b: a.unionByName(b), [convert(bronze(t)).withColumn("_src", F.lit(t)) for t in BRONZE])
           .groupBy("_src", "reject_reason").agg(F.count("*").alias("n")).collect())
    bronze_rows = {t: 0 for t in BRONZE}
    rejects = {}
    for r in per:
        bronze_rows[r["_src"]] += int(r["n"])
        if r["reject_reason"] is not None:
            rejects.setdefault(r["reject_reason"], 0)
            rejects[r["reject_reason"]] += int(r["n"])
    total_bronze = sum(bronze_rows.values())
    total_rejects = sum(rejects.values())
    reconciliation = [{"table": t, "delta_version": versions[t], "rows": bronze_rows[t], "expected_from_load_receipt": e,
                       "matches": bronze_rows[t] == e} for t, e in zip(BRONZE, EXPECTED_BRONZE_ROWS)]
    save("01_bronze_counts_and_rejects.json", {"bronze": reconciliation, "rejects_by_reason": rejects})
    print(json.dumps({"bronze": reconciliation, "rejects_by_reason": rejects}, indent=2))
    if not all(r["matches"] for r in reconciliation):
        raise RuntimeError("Bronze snapshot counts differ from the load receipt; Silver NOT written.")

    # Write Silver (create-only) and, only if needed, the reject table.
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.silver")
    unified = reduce(lambda a, b: a.unionByName(b), [convert(bronze(t)) for t in BRONZE])
    to_silver(unified).write.format("delta").mode("error").saveAsTable(SILVER)
    if total_rejects:
        (unified.where(F.col("reject_reason").isNotNull())
                .select("event_time", "event_type", "product_id", "user_id", "reject_reason")
                .write.format("delta").mode("error").saveAsTable(REJECTS))
    spark.sql(f"COMMENT ON TABLE {SILVER} IS 'Silver events: user_id BIGINT, product_id BIGINT, event_type STRING, event_time TIMESTAMP (UTC). "
              f"Built from seven Bronze tables at Delta versions {json.dumps(versions)}. Other Bronze columns intentionally not carried. "
              f"Not deduplicated. Rejected rows: {total_rejects} (see silver_load reports).'")

    # Pass 2: verify what was actually written.
    s = spark.table(SILVER)
    schema = [{"name": f.name, "type": f.dataType.simpleString(), "nullable": f.nullable} for f in s.schema.fields]
    v = s.agg(F.count("*").alias("rows"),
              *[F.sum(F.col(c).isNull().cast("long")).alias(c + "_nulls") for c in SILVER_COLUMNS],
              F.sum((F.col("user_id") <= 0).cast("long")).alias("user_id_nonpositive"),
              F.sum((F.col("product_id") <= 0).cast("long")).alias("product_id_nonpositive"),
              F.min("user_id").alias("user_id_min"), F.max("user_id").alias("user_id_max"),
              F.min("product_id").alias("product_id_min"), F.max("product_id").alias("product_id_max"),
              F.min("event_time").alias("event_time_min"), F.max("event_time").alias("event_time_max"),
              F.sum(((F.col("event_time") < F.lit("2019-10-01").cast("timestamp")) |
                     (F.col("event_time") >= F.lit("2020-05-01").cast("timestamp"))).cast("long")).alias("event_time_outside_oct2019_apr2020"),
              F.sum((~F.col("event_type").isin(EXPECTED_TYPES)).cast("long")).alias("unexpected_event_types")).first().asDict()
    types = {r["event_type"]: int(r["count"]) for r in s.groupBy("event_type").count().collect()}
    # Persist duplicate groups once (one shuffle), then summarise from the small saved result.
    dup_path = f"{out}/duplicate_groups_4col"
    duplicate_groups(s, SILVER_COLUMNS).write.mode("error").parquet(dup_path)
    groups = spark.read.parquet(dup_path)
    dup = duplicate_summary(groups)
    dup["groups_artifact"] = dup_path
    dup["examples"] = [r.asDict() for r in groups.orderBy(F.desc("copies"), "user_id", "product_id", "event_time").limit(10).collect()]
    by_type = {r["event_type"]: {"rows_in_duplicate_groups": int(r["rows"]), "surplus": int(r["surplus"])}
               for r in groups.groupBy("event_type").agg(F.sum("copies").alias("rows"), F.sum(F.col("copies") - 1).alias("surplus")).collect()}
    dup["by_event_type"] = by_type
    dup["definition"] = "Rows identical in all four Silver columns (same user, product, event type and second). Not removed."

    expected_types = {"user_id": "bigint", "product_id": "bigint", "event_type": "string", "event_time": "timestamp"}
    checks = {
        "silver_rows_equal_bronze_minus_rejects": v["rows"] == total_bronze - total_rejects,
        "columns_exact": [c["name"] for c in schema] == SILVER_COLUMNS,
        "types_correct": {c["name"]: c["type"] for c in schema} == expected_types,
        "no_nulls_introduced": all(v[c + "_nulls"] == 0 for c in SILVER_COLUMNS),
        "no_nonpositive_ids": v["user_id_nonpositive"] == 0 and v["product_id_nonpositive"] == 0,
        "timestamps_in_range": v["event_time_outside_oct2019_apr2020"] == 0,
        "only_expected_event_types": v["unexpected_event_types"] == 0 and set(types) <= set(EXPECTED_TYPES),
    }
    report = {"silver_table": SILVER, "report_path": out, "bronze": reconciliation, "bronze_total": total_bronze,
              "silver_rows": v["rows"], "rejected_rows": total_rejects, "rejects_by_reason": rejects,
              "reject_table": REJECTS if total_rejects else None, "schema": schema, "verification": v,
              "event_type_counts": types, "duplicates_4_columns": dup, "checks": checks,
              "passed": all(checks.values()), "started_utc": started.isoformat(),
              "completed_utc": datetime.now(timezone.utc).isoformat()}
    save("02_silver_report.json", report)
    print(json.dumps(report, indent=2, default=str))
    if not report["passed"]:
        raise RuntimeError("Silver verification failed; see report. Table left in place for inspection.")
    save("COMPLETE.json", {"status": "COMPLETE", "silver_rows": v["rows"], "report": f"{out}/02_silver_report.json"})
    return {"status": "COMPLETE", "report_path": out, "silver_rows": v["rows"], "rejected_rows": total_rejects}


# COMMAND ----------
if __name__ == "__main__":
    dbutils.widgets.text("mode", "full")
    mode = dbutils.widgets.get("mode").strip().lower()
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    result = run_fixtures(spark) if mode.startswith("fixture") else run_full(spark, dbutils)
    dbutils.notebook.exit(json.dumps(result, default=str))
