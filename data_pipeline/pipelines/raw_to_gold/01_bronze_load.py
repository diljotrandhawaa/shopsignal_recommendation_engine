# Databricks notebook source
# MAGIC %md
# MAGIC # 01 Bronze load: raw monthly CSVs -> one raw-preserving Delta table per month
# MAGIC Faithful copy of `bronze/load_bronze.py` (run 496081860744257).
# MAGIC * All nine CSV fields remain **strings**: no casting, filtering or deduplication. Empty CSV fields -> NULL.
# MAGIC * One managed Delta table per month (no LOCATION), named `<catalog>.<bronze_schema>.<prefix><yyyy>_<mon>`.
# MAGIC * Preflight: all 7 source files must exist and be non-empty; with `mode=create_only` (default) existing
# MAGIC   tables are refused before anything is written.
# MAGIC
# MAGIC Parameterized: `source_path` (S3 prefix or `/Volumes/<cat>/<schema>/<volume>/` folder holding the 7 files),
# MAGIC `file_name_pattern` (default `{month}.csv.gz`, e.g. `{month}.csv` for uncompressed Kaggle files),
# MAGIC `catalog`, `bronze_schema`, `bronze_table_prefix`, `mode`.

# COMMAND ----------
import json
import os
import sys

sys.path.insert(0, os.getcwd())  # notebook folder: makes pipeline_config importable
import pipeline_config as cfg
from pyspark.sql.types import StructType, StructField, StringType

params = cfg.get_params(dbutils, ["source_path", "file_name_pattern", "catalog", "bronze_schema",
                                  "bronze_table_prefix", "mode"])
SOURCE = params["source_path"]
MONTHS = cfg.MONTHS
COLUMNS = cfg.BRONZE_COLUMNS
CSV_SCHEMA = StructType([StructField(name, StringType(), True) for name in COLUMNS])


def file_name(month):
    return params["file_name_pattern"].format(month=month)


def table_name(month):
    return cfg.bronze_table(params, month)


# COMMAND ----------
def load_bronze(spark, dbutils):
    expected = {file_name(m): m for m in MONTHS}
    files = {f.name: f for f in dbutils.fs.ls(SOURCE) if f.name in expected}
    missing = sorted(set(expected) - set(files))
    if missing:
        raise RuntimeError(f"Missing source files: {missing}")
    if any(f.size <= 0 for f in files.values()):
        raise RuntimeError("Empty source file detected")

    # Preflight all destinations before creating any tables.
    cfg.refuse_existing(spark, params, [table_name(m) for m in MONTHS])
    spark.sql(f"CREATE SCHEMA IF NOT EXISTS {params['catalog']}.{params['bronze_schema']}")

    results = []
    for month in MONTHS:
        path = SOURCE + file_name(month)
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
        # create_only -> Spark 'error' mode (canonical, Spark Connect/serverless). No LOCATION: managed Delta.
        cfg.write_delta(frame, params, target)
        table = spark.table(target)
        assert table.columns == COLUMNS, f"Column mismatch: {target}"
        assert all(f.dataType == StringType() for f in table.schema.fields), target
        count = table.count()
        if count == 0:
            raise RuntimeError(f"Empty output: {target}")
        detail = spark.sql(f"DESCRIBE DETAIL {target}").first().asDict()
        assert detail["format"] == "delta", target
        size = files[file_name(month)].size
        comment = (f"Bronze source: {path}. All original CSV columns retained as strings; "
                   "no filters, casts or deduplication. Empty CSV fields parsed as NULL. "
                   f"Source compressed bytes: {size}.")
        spark.sql(f"COMMENT ON TABLE {target} IS '{comment}'")
        results.append({"table": target, "source": path, "source_bytes": size,
                        "rows": count, "format": detail["format"], "location": detail["location"]})
        print(results[-1], flush=True)
    return results


# COMMAND ----------
result = load_bronze(spark, dbutils)
print(json.dumps(result, indent=2))

expected = cfg.load_expected()["bronze"]
actual = {m: r["rows"] for m, r in zip(MONTHS, result)}
actual["total_rows"] = sum(r["rows"] for r in result)
want = {m: v["rows"] for m, v in expected["months"].items()}
want["total_rows"] = expected["total_rows"]
cfg.compare_counts("bronze", actual, want, params)  # warn only (original had no count gate here)

dbutils.notebook.exit(json.dumps(result))
