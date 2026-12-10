"""Shared parameters and helpers for the raw -> gold pipeline notebooks.

Plain Python module (NOT a notebook) so each notebook can `import pipeline_config`
from the same folder (workspace files / bundle sync). Keep it small: widgets,
defaults, table-name builders and the expected-count comparison only.
The transformation logic itself lives in each stage notebook, copied from the originals.
"""
import json
import os

# ---------------------------------------------------------------------------
# Constants copied from the original notebooks (never parameterized).
MONTHS = ["2019-Oct", "2019-Nov", "2019-Dec", "2020-Jan", "2020-Feb", "2020-Mar", "2020-Apr"]
BRONZE_COLUMNS = ["event_time", "event_type", "product_id", "category_id", "category_code",
                  "brand", "price", "user_id", "user_session"]
SILVER_COLUMNS = ["user_id", "product_id", "event_type", "event_time"]
EXPECTED_TYPES = ["view", "cart", "purchase"]
VIEW_GAP_SECONDS = 5            # dedup: drop a view within 5 s of the previous same (user, product, view)
CART_PURCHASE_GAP_SECONDS = 10  # dedup: drop a cart/purchase within 10 s of the previous same event
EXCLUDED_DATES = ["2019-11-15", "2020-01-02", "2020-04-20", "2020-04-21"]  # whole UTC days
COHORT_START = "2020-01-01"         # inclusive, UTC
COHORT_END_EXCLUSIVE = "2020-04-01"  # exclusive, UTC
COHORT_REQUIRED_PURCHASE_MONTHS = 3

# ---------------------------------------------------------------------------
# Parameters. Defaults = OUR workspace, so a default run reproduces our tables.
DEFAULTS = {
    "source_path": "s3://rees-46-ecommerce-activity/raw/",
    "file_name_pattern": "{month}.csv.gz",
    "catalog": "customer_behavior_data",
    "bronze_schema": "bronze",
    "silver_schema": "silver",
    "gold_schema": "gold",
    "bronze_table_prefix": "events_",
    "silver_table": "events",
    "rejects_table": "events_rejected",
    "dedup_table": "events_dedup",
    "filtered_table": "events_filtered",
    "cohort_table": "events_jan_mar_recurring_buyers",
    "silver_report_path": "/Volumes/customer_behavior_data/default/customer_behavior_data/silver_load",
    "dedup_source_version": "latest",
    "filter_source_version": "latest",
    "cohort_source_version": "latest",
    "mode": "create_only",
}
MODES = ("create_only", "overwrite")


def get_params(dbutils, names):
    """Declare text widgets (defaults above) and return their stripped values."""
    params = {}
    for name in names:
        dbutils.widgets.text(name, DEFAULTS[name])
        params[name] = dbutils.widgets.get(name).strip()
    if "mode" in params:
        params["mode"] = params["mode"].lower()
        if params["mode"] not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {params['mode']!r}")
    if "source_path" in params and not params["source_path"].endswith("/"):
        params["source_path"] += "/"
    print(json.dumps({"parameters": params}, indent=2), flush=True)
    return params


def uses_defaults(params):
    """True when every parameter that determines WHICH data is read/written equals our defaults.
    (mode and *_source_version do not change content, so they are ignored here.)"""
    ignore = {"mode", "dedup_source_version", "filter_source_version", "cohort_source_version",
              "silver_report_path"}
    return all(params[k] == DEFAULTS[k] for k in params if k not in ignore)


def fq(params, schema_key, table_key_or_name):
    name = params.get(table_key_or_name, table_key_or_name)
    return f"{params['catalog']}.{params[schema_key]}.{name}"


def bronze_table(params, month):
    return fq(params, "bronze_schema", params["bronze_table_prefix"] + month.lower().replace("-", "_"))


def write_mode(params):
    """create_only -> Spark 'error' (the originals' canonical, serverless-compatible create-only mode)."""
    return "error" if params["mode"] == "create_only" else "overwrite"


def write_delta(df, params, target):
    writer = df.write.format("delta").mode(write_mode(params))
    if params["mode"] == "overwrite":
        writer = writer.option("overwriteSchema", "true")
    writer.saveAsTable(target)


def refuse_existing(spark, params, tables):
    """Original preflight: refuse to touch existing targets. Skipped only in overwrite mode."""
    existing = [t for t in tables if spark.catalog.tableExists(t)]
    if existing and params["mode"] == "create_only":
        raise RuntimeError(f"Refusing to overwrite existing tables (mode=create_only): {existing}")
    if existing:
        print(f"WARNING mode=overwrite: will replace {existing}", flush=True)


def read_pinned(spark, table, version_param):
    """Read a Delta table at a version. 'latest' pins the latest version seen at notebook start
    (same pattern the original Silver loader used for Bronze)."""
    if version_param.lower() == "latest":
        version = int(spark.sql(f"DESCRIBE HISTORY {table} LIMIT 1").first()["version"])
    else:
        version = int(version_param)
    print(f"Reading {table} VERSION AS OF {version}", flush=True)
    return spark.read.option("versionAsOf", version).table(table), version


def load_expected():
    here = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(here, "expected_counts.json"), encoding="utf-8") as fh:
        return json.load(fh)


def compare_counts(stage, actual, expected, params, fail_on_mismatch=False):
    """Print actual vs expected. Raise only if fail_on_mismatch AND parameters are our defaults
    (i.e. where the original notebook itself failed); otherwise warn."""
    rows, mismatches = [], []
    for key in sorted(set(expected) | set(actual)):
        a, e = actual.get(key), expected.get(key)
        ok = a == e
        rows.append({"check": key, "actual": a, "expected": e, "match": ok})
        if not ok:
            mismatches.append(key)
    print(json.dumps({"stage": stage, "count_checks": rows}, indent=2, default=str), flush=True)
    if not mismatches:
        print(f"[{stage}] all {len(rows)} counts match expected_counts.json", flush=True)
    elif uses_defaults(params) and fail_on_mismatch:
        raise RuntimeError(f"[{stage}] counts differ from expected_counts.json: {mismatches}")
    elif uses_defaults(params):
        print(f"WARNING [{stage}] counts differ from expected_counts.json: {mismatches}", flush=True)
    else:
        print(f"NOTE [{stage}] parameters differ from our defaults; {len(mismatches)} count(s) differ "
              f"from our recorded run (informational only): {mismatches}", flush=True)
    return rows
