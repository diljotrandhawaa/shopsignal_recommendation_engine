# Databricks notebook source
"""Read-only, per-table bronze profiling. Never cleans or overwrites source tables.
Missing = SQL NULL OR empty string OR whitespace-only string (disjoint counts).
Text placeholders are reported separately, not assumed missing.
Distinct counts and price percentiles are approximate; other counts are exact.
Duplicate estimates are NOT exact duplicate counts; do not use them to deduplicate.
"""
import json
from datetime import datetime, timezone
from pyspark.sql import functions as F

CATALOG = "customer_behavior_data"
MONTHS = ["2019_oct", "2019_nov", "2019_dec", "2020_jan", "2020_feb", "2020_mar", "2020_apr"]
TABLES = [f"{CATALOG}.bronze.events_{month}" for month in MONTHS]
COLUMNS = ["event_time", "event_type", "product_id", "category_id", "category_code", "brand", "price", "user_id", "user_session"]
PLACEHOLDERS = ["null", "none", "nan", "n/a", "na", "unknown", "missing"]
RUN_TAG = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
OUTPUT = f"/Volumes/{CATALOG}/default/{CATALOG}/profiling/{RUN_TAG}"


def clean_space(column):
    # Includes tabs/newlines, Unicode separators and nonbreaking spaces.
    return F.regexp_replace(column, r"[\s\p{Z}]+", "")


def is_missing(column):
    return column.isNull() | (clean_space(column) == "")


def count_when(condition, name):
    return F.coalesce(F.sum(F.when(condition, 1).otherwise(0)), F.lit(0)).cast("long").alias(name)


def percentage(numerator, denominator):
    return None if denominator == 0 else 100.0 * numerator / denominator


def display_missingness(rows):
    schema = ("column STRING, rows LONG, null_count LONG, empty_string_count LONG, "
              "whitespace_only_count LONG, missing_count LONG, missing_rate_pct DOUBLE, "
              "null_rate_pct DOUBLE, empty_string_rate_pct DOUBLE, whitespace_only_rate_pct DOUBLE, "
              "placeholder_candidate_count LONG, distinct_nonnull_approx LONG, min_length INT, max_length INT, table STRING")
    return spark.createDataFrame(rows, schema=schema)


def records(frame):
    return [row.asDict(recursive=True) for row in frame.collect()]


# COMMAND ----------
def test_missingness(spark):
    fixture = spark.createDataFrame([(None,), ("",), (" ",), ("\t\n",), ("\u00a0",), ("x",), ("null",)], "value STRING")
    c = F.col("value")
    result = fixture.agg(count_when(c.isNull(), "nulls"), count_when(c == "", "empty"),
                         count_when(c.isNotNull() & (c != "") & (clean_space(c) == ""), "whitespace"),
                         count_when(is_missing(c), "missing")).first().asDict()
    assert result == {"nulls": 1, "empty": 1, "whitespace": 3, "missing": 5}, result
    assert percentage(0, 0) is None
    assert percentage(1, 4) == 25.0
    print("Missingness regression checks passed: NULL, empty, spaces, tabs/newlines, Unicode whitespace and literal null.")


def profile_table(spark, name):
    version = spark.sql(f"DESCRIBE HISTORY {name} LIMIT 1").first()["version"]
    df = spark.read.option("versionAsOf", version).table(name)
    if df.columns != COLUMNS:
        raise RuntimeError(f"Unexpected schema in {name}: {df.columns}")
    metrics = [F.count(F.lit(1)).alias("row_count")]
    for i, column_name in enumerate(COLUMNS):
        c = F.col(column_name)
        metrics += [
            count_when(c.isNull(), f"c{i}_null"),
            count_when(c == "", f"c{i}_empty"),
            count_when(c.isNotNull() & (c != "") & (clean_space(c) == ""), f"c{i}_whitespace"),
            count_when(F.lower(F.trim(c)).isin(PLACEHOLDERS), f"c{i}_placeholder"),
            F.approx_count_distinct(c, 0.02).alias(f"c{i}_distinct_approx"),
            F.min(F.length(c)).alias(f"c{i}_min_length"),
            F.max(F.length(c)).alias(f"c{i}_max_length"),
        ]
    # Safe casts only in derived profiling expressions; bronze stays all-string.
    price = F.expr("try_cast(price AS DOUBLE)")
    price_valid = price.isNotNull() & ~F.isnan(price) & (F.abs(price) != F.lit(float("inf")))
    finite_price = F.when(price_valid, price)
    timestamp = F.expr("try_to_timestamp(regexp_replace(event_time, ' UTC$', ''), 'yyyy-MM-dd HH:mm:ss')")
    metrics += [
        count_when(~is_missing(F.col("price")) & ~price_valid, "price_invalid_nonmissing"),
        count_when(price_valid & (price < 0), "price_negative"),
        count_when(price_valid & (price == 0), "price_zero"),
        F.min(finite_price).alias("price_min"), F.max(finite_price).alias("price_max"),
        F.avg(finite_price).alias("price_mean"),
        F.percentile_approx(finite_price, [0.01, 0.25, 0.5, 0.75, 0.99], 10000).alias("price_percentiles_approx"),
        count_when(~is_missing(F.col("event_time")) & timestamp.isNull(), "timestamp_invalid_nonmissing"),
        F.min(timestamp).alias("event_time_min"), F.max(timestamp).alias("event_time_max"),
        F.approx_count_distinct(F.struct(*[F.col(c) for c in COLUMNS]), 0.02).alias("distinct_rows_approx"),
    ]
    for c in ["product_id", "category_id", "user_id"]:
        parsed = F.expr(f"try_cast({c} AS BIGINT)")
        metrics += [count_when(~is_missing(F.col(c)) & parsed.isNull(), f"{c}_invalid_nonmissing"),
                    count_when(parsed <= 0, f"{c}_nonpositive"),
                    F.min(parsed).alias(f"{c}_min"), F.max(parsed).alias(f"{c}_max")]
    result = df.agg(*metrics).first().asDict()
    n = result["row_count"]
    columns = []
    for i, c in enumerate(COLUMNS):
        nulls, empty, whitespace = [result[f"c{i}_{key}"] for key in ["null", "empty", "whitespace"]]
        missing = nulls + empty + whitespace
        assert 0 <= missing <= n
        columns.append({"column": c, "rows": n, "null_count": nulls, "empty_string_count": empty,
                        "whitespace_only_count": whitespace, "missing_count": missing,
                        "missing_rate_pct": percentage(missing, n),
                        "null_rate_pct": percentage(nulls, n), "empty_string_rate_pct": percentage(empty, n),
                        "whitespace_only_rate_pct": percentage(whitespace, n),
                        "placeholder_candidate_count": result[f"c{i}_placeholder"],
                        "distinct_nonnull_approx": result[f"c{i}_distinct_approx"],
                        "min_length": result[f"c{i}_min_length"], "max_length": result[f"c{i}_max_length"]})
    summary = {k: v for k, v in result.items() if not k.startswith("c") or not k[1:2].isdigit()}
    summary["estimated_duplicate_rows"] = max(0, n - result["distinct_rows_approx"])
    summary["duplicate_note"] = "Estimate from approximate distinct whole rows, RSD=0.02; may under/overestimate. No deduplication key assumed."
    distributions = {}
    for c in ["event_type", "brand", "category_code"]:
        counts = df.groupBy(c).count().orderBy(F.desc("count"), F.col(c).asc_nulls_first())
        limit = 100 if c == "event_type" else 20
        distributions[c] = records(counts.limit(limit))
    daily = records(df.select(F.to_date(timestamp).alias("event_date")).groupBy("event_date").count().orderBy("event_date"))
    expected_month = {"oct": "10", "nov": "11", "dec": "12", "jan": "01", "feb": "02", "mar": "03", "apr": "04"}
    year, month = name.rsplit("events_", 1)[1].split("_")
    month_prefix = f"{year}-{expected_month[month]}"
    summary["valid_timestamp_rows_outside_expected_month"] = sum(r["count"] for r in daily if r["event_date"] is not None and not str(r["event_date"]).startswith(month_prefix))
    summary["daily_row_count_sum"] = sum(r["count"] for r in daily)
    assert summary["daily_row_count_sum"] == n
    report = {"table": name, "delta_version": version, "missing_definition": "NULL + empty string + whitespace-only; placeholder candidates excluded",
              "summary": summary, "columns": columns, "top_values": distributions, "daily_counts": daily}
    print(f"\nTABLE: {name}; Delta version: {version}; rows: {n:,}")
    print("column | NULL | empty | whitespace | missing | missing rate %")
    for c in columns:
        rate = "N/A (empty table)" if c["missing_rate_pct"] is None else f"{c['missing_rate_pct']:.6f}%"
        print(f"{c['column']} | {c['null_count']:,} | {c['empty_string_count']:,} | {c['whitespace_only_count']:,} | {c['missing_count']:,} | {rate}")
    print(json.dumps({"summary": summary, "top_values": distributions, "daily_counts": daily}, indent=2, default=str))
    display(display_missingness([{**c, "table": name} for c in columns]))
    return report


# COMMAND ----------
if __name__ == "__main__":
    missing_tables = [t for t in TABLES if not spark.catalog.tableExists(t)]
    if missing_tables:
        raise RuntimeError(f"Bronze load must finish first. Missing tables: {missing_tables}")
    spark.conf.set("spark.sql.session.timeZone", "UTC")
    test_missingness(spark)
    reports = []
    dbutils.fs.mkdirs(OUTPUT)
    for table in TABLES:
        report = profile_table(spark, table)
        # Persist each completed table independently, so partial work survives failures.
        dbutils.fs.put(f"{OUTPUT}/{table.rsplit('.', 1)[1]}.json", json.dumps(report, indent=2, default=str), False)
        reports.append(report)
    combined = [{"table": r["table"], **c} for r in reports for c in r["columns"]]
    assert len(reports) == 7 and len(combined) == 63
    print("\nALL SEVEN TABLES: per-column missingness")
    display(display_missingness(combined).orderBy("table", "column"))
    dbutils.fs.put(f"{OUTPUT}/all_columns.json", json.dumps(combined, indent=2, default=str), False)
    dbutils.fs.put(f"{OUTPUT}/COMPLETE.json", json.dumps({"tables": TABLES, "column_reports": len(combined), "path": OUTPUT}), False)
    dbutils.notebook.exit(json.dumps({"status": "COMPLETE", "tables": len(reports), "column_reports": len(combined), "report_path": OUTPUT}))
