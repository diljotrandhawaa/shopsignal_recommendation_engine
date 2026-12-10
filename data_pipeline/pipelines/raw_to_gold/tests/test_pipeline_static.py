"""Static + toy tests for pipelines/raw_to_gold. Stdlib only. Run:  python tests/test_pipeline_static.py

Checks:
  1. every notebook/module parses (ast); notebooks carry the Databricks header
  2. constants equal the ORIGINAL notebooks (months, columns, CSV options, dedup thresholds,
     excluded days, Jan-Mar window, cohort rule, silver patterns) - read from the original files
  3. Silver helper functions are AST-identical to the original load_silver_events.py
  4. defaults equal our workspace values; widgets <-> job parameters; job DAG order; serverless
  5. expected_counts.json is internally consistent and equals the saved receipts
  6. pure-python toy reimplementations of the dedup rule, day filter and cohort rule
"""
import ast
import json
import os
import re
import sys
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PIPE))  # project root
sys.path.insert(0, PIPE)
import pipeline_config as cfg  # noqa: E402  (pure python; pyspark not needed)

NOTEBOOKS = ["01_bronze_load.py", "02_silver_events.py", "03_silver_dedup.py",
             "04_gold_filter_days.py", "05_gold_recurring_buyers_jan_mar.py"]
ORIG = {
    "bronze": "bronze/load_bronze.py",
    "silver": "silver/load_silver_events.py",
    "dedup": "silver/dedup_silver_events.py",
    "filter": "gold/filter_events.py",
    "cohort": "gold/recurring_buyers_jan_mar.py",
}
RESULTS = []


def read(path):
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def orig(key):
    return read(os.path.join(ROOT, ORIG[key]))


def new(name):
    return read(os.path.join(PIPE, name))


def assigned_literal(src, name):
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets):
            return ast.literal_eval(node.value)
    raise KeyError(name)


def func_dump(src, name):
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.FunctionDef) and node.name == name:
            return ast.dump(node, annotate_fields=False, include_attributes=False)
    raise KeyError(name)


def option_calls(src):
    return re.findall(r'\.option\("([^"]+)",\s*"([^"]*)"\)', src)


def test(fn):
    try:
        fn()
        RESULTS.append(("PASS", fn.__name__, ""))
    except Exception as exc:  # noqa: BLE001
        RESULTS.append(("FAIL", fn.__name__, f"{type(exc).__name__}: {exc}"))
    return fn


# 1 -------------------------------------------------------------------------
@test
def notebooks_parse_and_have_header():
    for name in NOTEBOOKS:
        src = new(name)
        ast.parse(src, filename=name)
        assert src.splitlines()[0] == "# Databricks notebook source", name
        assert "COMMAND ----------" in src, name
        assert "import pipeline_config as cfg" in src, name
    cfg_src = new("pipeline_config.py")
    ast.parse(cfg_src)
    assert not cfg_src.startswith("# Databricks notebook source"), "config must stay a plain module"


# 2 -------------------------------------------------------------------------
@test
def bronze_constants_match_original():
    o = orig("bronze")
    assert cfg.MONTHS == assigned_literal(o, "MONTHS")
    assert cfg.BRONZE_COLUMNS == assigned_literal(o, "COLUMNS")
    assert cfg.DEFAULTS["source_path"] == assigned_literal(o, "SOURCE")
    assert cfg.DEFAULTS["catalog"] == assigned_literal(o, "CATALOG")
    assert cfg.DEFAULTS["bronze_schema"] == assigned_literal(o, "SCHEMA")
    assert option_calls(new("01_bronze_load.py")) == option_calls(o), "CSV reader options differ"
    # Original table naming: events_<month lower with _>
    params = dict(cfg.DEFAULTS)
    assert cfg.bronze_table(params, "2019-Oct") == "customer_behavior_data.bronze.events_2019_oct"
    assert cfg.DEFAULTS["file_name_pattern"].format(month="2020-Apr") == "2020-Apr.csv.gz"
    n = new("01_bronze_load.py")
    for snippet in ['raise RuntimeError(f"Missing source files: {missing}")', 'raise RuntimeError("Empty source file detected")',
                    "assert table.columns == COLUMNS", "assert all(f.dataType == StringType()",
                    'raise RuntimeError(f"Empty output: {target}")', 'assert detail["format"] == "delta"']:
        assert snippet in n and snippet in o, snippet


@test
def silver_constants_and_functions_match_original():
    o, n = orig("silver"), new("02_silver_events.py")
    for name in ["TS_PATTERN", "ID_PATTERN"]:
        assert assigned_literal(o, name) == assigned_literal(n, name), name
    assert cfg.EXPECTED_TYPES == assigned_literal(o, "EXPECTED_TYPES")
    assert cfg.SILVER_COLUMNS == assigned_literal(o, "SILVER_COLUMNS")
    assert [cfg.load_expected()["bronze"]["months"][m]["rows"] for m in cfg.MONTHS] == assigned_literal(o, "EXPECTED_BRONZE_ROWS")
    for fn in ["convert", "to_silver", "duplicate_groups", "duplicate_summary", "run_fixtures"]:
        assert func_dump(o, fn) == func_dump(n, fn), f"function {fn} differs from original"
    assert cfg.DEFAULTS["silver_report_path"] == "/Volumes/customer_behavior_data/default/customer_behavior_data/silver_load"
    assert 'spark.conf.set("spark.sql.session.timeZone", "UTC")' in n


@test
def dedup_rule_matches_original():
    o, n = orig("dedup"), new("03_silver_dedup.py")
    assert cfg.VIEW_GAP_SECONDS == 5 and cfg.CART_PURCHASE_GAP_SECONDS == 10
    assert 'F.col("seconds_since_prev") > 5' in o and 'F.col("seconds_since_prev") > 10' in o
    assert 'F.col("seconds_since_prev") > VIEW_GAP' in n and 'F.col("seconds_since_prev") > CART_PURCHASE_GAP' in n
    win = 'Window.partitionBy("user_id", "product_id", "event_type").orderBy("event_time")'
    assert win in o and win in n
    for s in ['F.lag("event_time").over(same_user_product_type)',
              'F.unix_timestamp("event_time") - F.unix_timestamp("prev_time")',
              'F.col("prev_time").isNull() |', 'events.filter(F.col("event_type") == "view")',
              'events.filter(F.col("event_type").isin("cart", "purchase"))',
              "views_dedup.unionByName(carts_purchases_dedup)"]:
        assert o.count(s) == n.count(s) and o.count(s) > 0, s
    assert '.mode("error")' in o and "customer_behavior_data.silver.events_dedup" in o
    assert cfg.fq(cfg.DEFAULTS, "silver_schema", "dedup_table") == "customer_behavior_data.silver.events_dedup"


@test
def filter_days_match_original():
    o, n = orig("filter"), new("04_gold_filter_days.py")
    assert cfg.EXCLUDED_DATES == assigned_literal(o, "excluded_dates")
    expr = '~F.to_date("event_time").cast("string").isin(excluded_dates)'
    assert expr in o and expr in n
    assert 'spark.conf.set("spark.sql.session.timeZone", "UTC")' in o and 'spark.conf.set("spark.sql.session.timeZone", "UTC")' in n
    assert "customer_behavior_data.gold.events_filtered" in o
    assert cfg.fq(cfg.DEFAULTS, "gold_schema", "filtered_table") == "customer_behavior_data.gold.events_filtered"


@test
def cohort_definition_matches_original():
    o, n = orig("cohort"), new("05_gold_recurring_buyers_jan_mar.py")
    assert cfg.EXCLUDED_DATES == assigned_literal(o, "EXCLUDED_DATES")
    assert cfg.SILVER_COLUMNS == assigned_literal(o, "COLUMNS")
    assert 'F.lit("2020-01-01").cast("timestamp")' in o and cfg.COHORT_START == "2020-01-01"
    assert 'F.lit("2020-04-01").cast("timestamp")' in o and cfg.COHORT_END_EXCLUSIVE == "2020-04-01"
    assert 'F.col("purchase_months") == 3' in o and cfg.COHORT_REQUIRED_PURCHASE_MONTHS == 3
    for s in ['F.countDistinct(F.date_trunc("month", F.col("event_time"))).alias("purchase_months")',
              '(~F.to_date("event_time").isin(EXCLUDED_DATES))',
              'window_events.join(eligible_users, "user_id", "left_semi").select(*COLUMNS)',
              '"struct<user_id:bigint,product_id:bigint,event_type:string,event_time:timestamp>"',
              'F.col("event_time") >= F.lit(', 'F.col("event_time") < F.lit(']:
        assert s in o and s in n, s
    assert assigned_literal(o, "TARGET") == cfg.fq(cfg.DEFAULTS, "gold_schema", "cohort_table")
    assert assigned_literal(o, "SOURCE") == cfg.fq(cfg.DEFAULTS, "gold_schema", "filtered_table")


# 4 -------------------------------------------------------------------------
def assigned_widget_names(src):
    m = re.search(r"cfg\.get_params\(dbutils, \[(.*?)\]\)", src, re.S)
    return re.findall(r'"(\w+)"', m.group(1))


@test
def widgets_match_job_parameters_and_dag():
    job = new("resources/raw_to_gold_job.yml")
    bundle = new("databricks.yml")
    job_params = re.findall(r"\{name: (\w+), default:", job)
    assert sorted(job_params) == sorted(cfg.DEFAULTS), (sorted(job_params), sorted(cfg.DEFAULTS))
    for name in NOTEBOOKS:
        widgets = assigned_widget_names(new(name))
        assert set(widgets) <= set(job_params), (name, widgets)
    paths = re.findall(r"notebook_path: \.\./(\S+)", job)
    assert paths == NOTEBOOKS, paths
    keys = re.findall(r"task_key: (\w+)\n", job)
    deps = re.findall(r"depends_on: \[\{task_key: (\w+)\}\]", job)
    assert deps == keys[:-1], (keys, deps)
    strip = lambda text: "\n".join(l.split("#")[0] for l in text.splitlines())  # noqa: E731  ignore YAML comments
    for forbidden in ["new_cluster", "existing_cluster_id", "job_cluster_key", "node_type_id", "spark_version"]:
        assert forbidden not in strip(job) and forbidden not in strip(bundle), forbidden
    for var, default in cfg.DEFAULTS.items():
        if var.endswith("_source_version"):
            assert f"{{name: {var}, default: latest}}" in job
            continue
        m = re.search(rf"^  {var}:\n(?:    description: .*\n)?    default: (.*)$", bundle, re.M)
        assert m, var
        assert m.group(1).strip().strip('"') == default, (var, m.group(1), default)


@test
def modes_and_create_only_default():
    assert cfg.DEFAULTS["mode"] == "create_only"
    assert cfg.write_mode({"mode": "create_only"}) == "error"
    assert cfg.write_mode({"mode": "overwrite"}) == "overwrite"
    assert cfg.uses_defaults(dict(cfg.DEFAULTS))
    p = dict(cfg.DEFAULTS, catalog="team_catalog")
    assert not cfg.uses_defaults(p)
    assert cfg.uses_defaults(dict(cfg.DEFAULTS, mode="overwrite", cohort_source_version="3"))


# 5 -------------------------------------------------------------------------
@test
def expected_counts_consistent_with_receipts():
    e = cfg.load_expected()
    receipt = json.loads(read(os.path.join(ROOT, "bronze/bronze_load_receipt.json")))
    assert [r["rows"] for r in receipt] == [e["bronze"]["months"][m]["rows"] for m in cfg.MONTHS]
    assert e["bronze"]["total_rows"] == 411709736 == e["silver"]["rows"]
    assert sum(e["silver"]["event_type_counts"].values()) == 411709736
    assert e["dedup"]["rows"] == 403862202 == sum(e["dedup"]["event_type_counts"].values())
    assert e["dedup"]["rows"] == e["filtered"]["source_rows"]
    assert e["filtered"]["rows"] == 391231227 == sum(e["filtered"]["rows_by_utc_month_and_type"].values())
    assert e["filtered"]["removed_rows"] == sum(e["filtered"]["removed_by_utc_day"].values()) == 403862202 - 391231227
    assert sorted(e["filtered"]["removed_by_utc_day"]) == cfg.EXCLUDED_DATES
    c = e["cohort"]
    assert (c["events"], c["users"], c["products"]) == (7734928, 39898, 194756)
    assert sum(c["rows_by_utc_month_and_type"].values()) == c["events"]
    fr = json.loads(read(os.path.join(ROOT, "gold/filtered_events_run/execution_receipt.json")))
    assert fr["retained_rows"] == e["filtered"]["rows"] and fr["removed_by_utc_day"] == e["filtered"]["removed_by_utc_day"]
    cr = json.loads(read(os.path.join(ROOT, "gold/recurring_buyers_jan_mar_run/execution_receipt.json")))
    assert int(cr["audit"][0]["events"]) == c["events"] and int(cr["audit"][0]["users"]) == c["users"]


# 6 -------------------------------------------------------------------------
def dedup_pure(rows):
    """rows: (user, product, type, datetime). Mirror of 03: lag over (user, product, type) ordered by time;
    keep if first or gap > threshold (5 s views, 10 s cart/purchase). Gap is to the previous ORIGINAL event."""
    out, groups = [], {}
    for r in rows:
        groups.setdefault(r[:3], []).append(r)
    for key, evs in groups.items():
        evs = sorted(evs, key=lambda r: r[3])
        limit = cfg.VIEW_GAP_SECONDS if key[2] == "view" else cfg.CART_PURCHASE_GAP_SECONDS
        prev = None
        for r in evs:
            if prev is None or (r[3] - prev).total_seconds() > limit:
                out.append(r)
            prev = r[3]
    return sorted(out)


def filter_days_pure(rows):
    return [r for r in rows if r[3].strftime("%Y-%m-%d") not in cfg.EXCLUDED_DATES]


def cohort_pure(rows):
    start = datetime.fromisoformat(cfg.COHORT_START)
    end = datetime.fromisoformat(cfg.COHORT_END_EXCLUSIVE)
    win = [r for r in rows if start <= r[3] < end and r[3].strftime("%Y-%m-%d") not in cfg.EXCLUDED_DATES]
    months = {}
    for r in win:
        if r[2] == "purchase":
            months.setdefault(r[0], set()).add((r[3].year, r[3].month))
    users = {u for u, m in months.items() if len(m) == cfg.COHORT_REQUIRED_PURCHASE_MONTHS}
    return [r for r in win if r[0] in users]


@test
def toy_dedup_rule():
    t0 = datetime(2020, 1, 5, 10, 0, 0)
    s = lambda sec: t0 + timedelta(seconds=sec)  # noqa: E731
    rows = [
        (1, 10, "view", s(0)), (1, 10, "view", s(5)), (1, 10, "view", s(11)),   # 5 s -> drop; 6 s -> keep
        (1, 10, "view", s(14)), (1, 10, "view", s(17)), (1, 10, "view", s(20)),  # 3 s chain -> all dropped
        (1, 10, "view", s(20)),                                                  # exact duplicate -> dropped
        (1, 10, "cart", s(1)), (1, 10, "cart", s(11)), (1, 10, "cart", s(22)),    # 10 s drop; 11 s keep
        (1, 10, "purchase", s(2)), (1, 10, "purchase", s(8)),                     # 6 s purchase -> drop
        (1, 11, "view", s(1)),                                                    # other product: independent
        (2, 10, "view", s(1)),                                                    # other user: independent
        (1, 10, "purchase", s(13)),                                               # 5 s after the (dropped) s(8) -> drop
    ]
    kept = dedup_pure(rows)
    expected = sorted([
        (1, 10, "view", s(0)), (1, 10, "view", s(11)),
        (1, 10, "cart", s(1)), (1, 10, "cart", s(22)),
        (1, 10, "purchase", s(2)),
        (1, 11, "view", s(1)), (2, 10, "view", s(1)),
    ])
    assert kept == expected, kept
    # view vs cart of the same product are never compared:
    assert dedup_pure([(1, 1, "view", s(0)), (1, 1, "cart", s(1))]) == [(1, 1, "cart", s(1)), (1, 1, "view", s(0))]


@test
def toy_day_filter_utc_boundaries():
    rows = [(1, 1, "view", datetime(2019, 11, 14, 23, 59, 59)), (1, 1, "view", datetime(2019, 11, 15, 0, 0, 0)),
            (1, 1, "purchase", datetime(2019, 11, 15, 23, 59, 59)), (1, 1, "view", datetime(2019, 11, 16, 0, 0, 0)),
            (1, 1, "cart", datetime(2020, 1, 2, 12, 0, 0)), (1, 1, "cart", datetime(2020, 4, 20, 1, 0, 0)),
            (1, 1, "cart", datetime(2020, 4, 21, 23, 0, 0)), (1, 1, "cart", datetime(2020, 4, 22, 0, 0, 0))]
    kept = filter_days_pure(rows)
    assert [r[3] for r in kept] == [datetime(2019, 11, 14, 23, 59, 59), datetime(2019, 11, 16, 0, 0, 0),
                                    datetime(2020, 4, 22, 0, 0, 0)]


@test
def toy_cohort_rule():
    d = datetime
    rows = [
        # user 1: purchases Jan, Feb, Mar -> in cohort; April event and Dec event excluded by window
        (1, 5, "purchase", d(2020, 1, 3)), (1, 5, "purchase", d(2020, 2, 3)), (1, 6, "purchase", d(2020, 3, 31, 23, 59, 59)),
        (1, 7, "view", d(2020, 1, 4)), (1, 7, "view", d(2020, 4, 1, 0, 0, 0)), (1, 7, "view", d(2019, 12, 31, 23, 59, 59)),
        # user 2: Jan purchase only on excluded 2020-01-02 -> not 3 months
        (2, 5, "purchase", d(2020, 1, 2, 10)), (2, 5, "purchase", d(2020, 2, 3)), (2, 5, "purchase", d(2020, 3, 3)),
        # user 3: carts every month but purchases in two months only
        (3, 5, "cart", d(2020, 1, 3)), (3, 5, "purchase", d(2020, 2, 3)), (3, 5, "purchase", d(2020, 3, 3)),
        # user 4: three purchases, all in January -> 1 month
        (4, 5, "purchase", d(2020, 1, 3)), (4, 5, "purchase", d(2020, 1, 4)), (4, 5, "purchase", d(2020, 1, 5)),
    ]
    out = cohort_pure(rows)
    assert {r[0] for r in out} == {1}
    assert len(out) == 4  # 3 purchases + Jan view; Apr-01 00:00:00 and Dec-31 excluded


if __name__ == "__main__":
    for status, name, msg in RESULTS:
        print(f"{status}  {name}  {msg}")
    failed = [r for r in RESULTS if r[0] == "FAIL"]
    print(f"\n{len(RESULTS) - len(failed)}/{len(RESULTS)} passed")
    sys.exit(1 if failed else 0)
