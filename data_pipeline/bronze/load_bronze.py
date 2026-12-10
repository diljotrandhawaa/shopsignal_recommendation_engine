# Databricks notebook source
"""One raw-preserving Delta table per source month.
Run on Databricks notebook compute with access to the external location.
All nine CSV fields remain strings: no casting, filtering or deduplication.
Existing tables are refused, not appended to or overwritten.
Delta tables use catalog-managed storage, NOT the source S3 raw prefix.
"""
from pyspark.sql.types import StructType, StructField, StringType

SOURCE = "s3://rees-46-ecommerce-activity/raw/"
CATALOG = "customer_behavior_data"
SCHEMA = "bronze"
MONTHS = ["2019-Oct", "2019-Nov", "2019-Dec", "2020-Jan", "2020-Feb", "2020-Mar", "2020-Apr"]
COLUMNS = ["event_time", "event_type", "product_id", "category_id", "category_code", "brand", "price", "user_id", "user_session"]
CSV_SCHEMA = StructType([StructField(name, StringType(), True) for name in COLUMNS])


def table_name(month):
    return f"{CATALOG}.{SCHEMA}.events_{month.lower().replace('-', '_')}"


# COMMAND ----------
def load_bronze(spark, dbutils):
    expected = {f"{m}.csv.gz": m for m in MONTHS}
    files = {f.name: f for f in dbutils.fs.ls(SOURCE) if f.name in expected}
    missing = sorted(set(expected) - set(files))
    if missing:
        raise RuntimeError(f"Missing source files: {missing}")
    if any(f.size <= 0 for f in files.values()):
        raise RuntimeError("Empty source file detected")

    # Preflight all destinations before creating any tables.
    existing = [table_name(m) for m in MONTHS if spark.catalog.tableExists(table_name(m))]
    if existing:
        raise RuntimeError(f"Refusing to overwrite existing tables: {existing}")
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {CATALOG}.{SCHEMA}")

    results = []
    for month in MONTHS:
        path = SOURCE + month + ".csv.gz"
        target = table_name(month)
        print(f"Reading {path} -> {target}", flush=True)
        frame = (spark.read.format("csv")
                 .schema(CSV_SCHEMA)
                 .option("header", "true")
                 .option("enforceSchema", "false")
                 .option("mode", "FAILFAST")
                 .option("ignoreLeadingWhiteSpace", "false")
                 .option("ignoreTrailingWhiteSpace", "false")
                 .option("nullValue", "")
                 .load(path))
        # Spark Connect uses the canonical 'error' mode. No LOCATION: managed Delta.
        frame.write.format("delta").mode("error").saveAsTable(target)
        table = spark.table(target)
        assert table.columns == COLUMNS, f"Column mismatch: {target}"
        assert all(f.dataType == StringType() for f in table.schema.fields), target
        count = table.count()
        if count == 0:
            raise RuntimeError(f"Empty output: {target}")
        detail = spark.sql(f"DESCRIBE DETAIL {target}").first().asDict()
        assert detail["format"] == "delta", target
        comment = (f"Bronze source: {path}. All original CSV columns retained as strings; "
                   "no filters, casts or deduplication. Empty CSV fields parsed as NULL. "
                   f"Source compressed bytes: {files[month + '.csv.gz'].size}.")
        spark.sql(f"COMMENT ON TABLE {target} IS '{comment}'")
        results.append({"table": target, "source": path, "source_bytes": files[month + '.csv.gz'].size,
                        "rows": count, "format": detail["format"], "location": detail["location"]})
        print(results[-1], flush=True)
    return results


if __name__ == "__main__":
    import json
    result = load_bronze(spark, dbutils)
    print(json.dumps(result, indent=2))
    dbutils.notebook.exit(json.dumps(result))
