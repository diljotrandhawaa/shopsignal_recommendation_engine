# Raw → Gold pipeline (Jan–Mar 2020 recurring buyers)

One reusable, parameterized packaging of the five notebooks we actually ran to go from the raw REES46 monthly
CSV files to `customer_behavior_data.gold.events_jan_mar_recurring_buyers`, the table the ALS models train on.
The transformation logic is copied from the originals (they stay untouched in `bronze/`, `silver/`, `gold/` as the
historical record). Nothing here has been run on Databricks; only the local static tests below were run.

## What each stage does (plain language)

1. **Bronze load** – reads the seven monthly files (Oct 2019 … Apr 2020) and stores each one, untouched, as its own
   table. All nine columns stay text; nothing is filtered, converted or de-duplicated.
2. **Silver events** – stacks the seven months into one table with just the four columns we use (who, what product,
   what action, when), turning IDs into whole numbers and the time into a real UTC timestamp. Any row that could not be
   converted would go to a rejects table with a reason (our run had none). It first runs tiny built-in fixture checks.
3. **Silver dedup** – removes rapid repeats: a *view* of the same product by the same user within 5 seconds of their
   previous view of it, and a *cart*/*purchase* within 10 seconds of the previous same action. Different products or
   different action types are never compared.
4. **Gold filter days** – removes every event on four whole UTC days that were judged anomalous:
   2019-11-15, 2020-01-02, 2020-04-20, 2020-04-21.
5. **Gold Jan–Mar recurring buyers** – keeps every Jan–Mar 2020 event of the customers who bought something in
   **each** of January, February and March 2020 (April does not matter).

## Verified chain (original → packaged → output)

| # | Original notebook (run) | Packaged notebook | Reads | Writes (our names) |
|---|---|---|---|---|
| 1 | `bronze/load_bronze.py` (496081860744257) | `01_bronze_load.py` | `s3://rees-46-ecommerce-activity/raw/<YYYY-Mon>.csv.gz` ×7 | `customer_behavior_data.bronze.events_2019_oct` … `events_2020_apr` |
| 2 | `silver/load_silver_events.py` (fixtures 990050810220755, full 658348738251729) | `02_silver_events.py` | 7 Bronze tables, each pinned at its latest version at start | `silver.events` (+ `silver.events_rejected` only if rejects > 0; ours: none) |
| 3 | `silver/dedup_silver_events.py` (997976648499546) | `03_silver_dedup.py` | `silver.events` (original: unpinned/latest) | `silver.events_dedup` |
| 4 | `gold/filter_events.py` (274021404222530) | `04_gold_filter_days.py` | `silver.events_dedup` (original: VERSION AS OF 0) | `gold.events_filtered` |
| 5 | `gold/recurring_buyers_jan_mar.py` (937833205197786) | `05_gold_recurring_buyers_jan_mar.py` | `gold.events_filtered` (original: VERSION AS OF 3) | `gold.events_jan_mar_recurring_buyers` |

Inputs/outputs per stage, columns:

| Stage | Output columns / types | Write behaviour |
|---|---|---|
| 01 | `event_time, event_type, product_id, category_id, category_code, brand, price, user_id, user_session` – all STRING | managed Delta, one per month, table comment records source + bytes |
| 02 | `user_id BIGINT, product_id BIGINT, event_type STRING, event_time TIMESTAMP` (UTC) | Delta; JSON reports to `silver_report_path` |
| 03–05 | same four columns, unchanged types | Delta |

## Parameters (notebook widgets = job parameters)

Defaults are **our** workspace values, so a default run reproduces our tables.

| Parameter | Default | Used by |
|---|---|---|
| `source_path` | `s3://rees-46-ecommerce-activity/raw/` (or e.g. `/Volumes/<cat>/<schema>/<vol>/raw/`) | 01 |
| `file_name_pattern` | `{month}.csv.gz` (`{month}` = `2019-Oct` … `2020-Apr`) | 01 |
| `catalog` | `customer_behavior_data` | all |
| `bronze_schema` / `silver_schema` / `gold_schema` | `bronze` / `silver` / `gold` | all |
| `bronze_table_prefix` | `events_` (→ `events_2019_oct`) | 01, 02 |
| `silver_table`, `rejects_table`, `dedup_table` | `events`, `events_rejected`, `events_dedup` | 02, 03, 04 |
| `filtered_table`, `cohort_table` | `events_filtered`, `events_jan_mar_recurring_buyers` | 04, 05 |
| `silver_report_path` | `/Volumes/customer_behavior_data/default/customer_behavior_data/silver_load` (blank = print only) | 02 |
| `dedup_source_version`, `filter_source_version`, `cohort_source_version` | `latest` (= pin latest version at notebook start) or an integer | 03, 04, 05 |
| `mode` | `create_only` (refuse existing tables, like the originals) or `overwrite` | all |

Not parameterized (fixed logic): month list, CSV reader options, column list, ID/timestamp patterns, event-type
vocabulary, dedup thresholds 5 s / 10 s, the four excluded days, Jan–Mar window `[2020-01-01, 2020-04-01)` UTC and the
"purchase in all 3 months" rule.

## How a teammate runs it in their own workspace

1. **Get the data.** The seven REES46 monthly files (Oct 2019 – Apr 2020, "eCommerce behavior data from multi
   category store"). Our local copy came as a Kaggle archive (`data/archive (7)`) with uncompressed files named
   `2019-Oct_file.csv` …; we gzipped them to `2019-Oct.csv.gz` … and uploaded to S3. Either way works:
   * upload to a Unity Catalog volume, e.g. `/Volumes/<cat>/<schema>/<vol>/raw/`, and set `source_path` to it;
   * set `file_name_pattern` to match the names, e.g. `{month}.csv.gz`, `{month}.csv` or `{month}_file.csv`
     (Spark reads plain and gzipped CSV alike; gz is ~3× smaller to upload).
2. **Create a catalog** they can write to (Free Edition: use the workspace catalog or create one) and set `catalog`.
   Schemas are created if absent. Set `silver_report_path` to a volume folder they own, or blank.
3. **Deploy and run** (Databricks CLI ≥ 0.218, from this folder):
   ```
   databricks bundle validate -t dev
   databricks bundle deploy -t dev --var="catalog=my_catalog" --var="source_path=/Volumes/my_catalog/raw/files/" --var="silver_report_path="
   databricks bundle run raw_to_gold -t dev
   ```
   Or without the CLI: import the five notebooks **plus `pipeline_config.py` and `expected_counts.json` into the same
   workspace folder** (Git folder or workspace files), then run 01→05 in order, setting the widgets.
4. Check each task's output: every notebook prints its counts next to `expected_counts.json`.

## Expected counts (our recorded runs)

| Checkpoint | Rows |
|---|---|
| Bronze, per month | Oct 42,448,764 · Nov 67,501,979 · Dec 67,542,878 · Jan 55,967,041 · Feb 55,318,565 · Mar 56,341,241 · Apr 66,589,268 |
| Bronze total = Silver | 411,709,736 (0 rejects; view 385,746,849 / cart 19,114,063 / purchase 6,848,824) |
| Silver dedup | 403,862,202 (view 380,726,652 / cart 16,580,811 / purchase 6,554,739) |
| Gold filtered | 391,231,227 (removed 12,630,975: 11-15 6,145,853; 01-02 1,735,111; 04-20 2,360,249; 04-21 2,389,762) |
| Gold Jan–Mar cohort | 7,734,928 events · 39,898 users · 194,756 products · 2,814,817 user-product pairs |

Full detail (per month × type) is in `expected_counts.json`. Count comparison is **warn-only**, except where an original
notebook hard-failed (Silver's Bronze-vs-receipt reconciliation), which still fails when all content-defining
parameters equal our defaults. With other parameters (teammate catalog/paths) mismatches are printed as informational
– though with the same seven files every count should match.

## The `VERSION AS OF 1` finding

The ALS pipeline reads `gold.events_jan_mar_recurring_buyers VERSION AS OF 1`. The table's saved `DESCRIBE HISTORY`
(`models/runs/als_001/source_history_before.rows.json`) shows:

* **v0** – `CREATE TABLE AS SELECT` by our create-only job run 937833205197786: 7,734,928 rows in 14 files.
* **v1** – `OPTIMIZE` by Databricks **Predictive Optimization** (automatic maintenance job, 2026-11-30 20:12 UTC):
  14 files (62,724,650 bytes) compacted into 1 file; no rows added or removed.

So v1 is not a rerun or a correction; it is physically re-laid-out, data-identical v0 (it was simply the latest version
when the ALS work pinned its source; later reads confirmed 7,734,928 events / 39,898 users / 194,756 products at v1).
This pipeline reproduces the v0 = v1 content. Likewise `events_filtered` v1–v3 (read by the original cohort notebook
at v3) are Predictive Optimization `CLUSTER BY event_time` + `OPTIMIZE` commits on v0, so `latest` is equivalent.
A fresh table in another workspace will start at v0 and may gain such maintenance versions later.

## Deviations from the originals (deliberate, minimal)

* Hard-coded names/paths became widgets; `create_only` uses Spark `mode("error")` exactly like the originals;
  `overwrite` adds `overwriteSchema`.
* Stage 02 runs its fixtures and the full load in one task (originally two separate runs). Without a report volume
  the duplicate-group summary is computed directly instead of via a saved parquet file.
* Stages 03–05 pin their source to the latest version at notebook start (03 was unpinned; 04/05 pinned v0/v3 – see above).
* Added read-back checks/prints after writes (the originals verified via separate SQL); 04 adds
  `CREATE SCHEMA IF NOT EXISTS` for the gold schema (ours already existed); 03 sets the session time zone to UTC
  (no effect on its logic).
* Overwrite mode with 0 rejects leaves an older `events_rejected` table (if any) in place.

## Runtime notes

Our serverless runs: Silver full load ≈ 4 min, filter ≈ 1 min; Bronze (≈ 17.7 GB gz, ≈ 57 GB as plain CSV) and dedup (window over 411 M rows)
are the heavy steps. The job timeout is 4 h, `max_retries: 0` on each task (create-only jobs must not auto-retry),
`max_concurrent_runs: 1`. Dedup tie-break: same-second duplicates of the same key are identical rows, so which copy
is kept does not change the content.

## Local tests

`py -3.11 tests/test_pipeline_static.py` (stdlib only): parses every notebook, compares constants and the Silver
helper functions (AST-identical) against the original files, checks defaults, widgets ↔ job parameters, task order,
no cluster config, `expected_counts.json` vs the saved receipts, and runs pure-Python toy versions of the dedup rule,
day filter and cohort rule.

## Files

`01_bronze_load.py` · `02_silver_events.py` · `03_silver_dedup.py` · `04_gold_filter_days.py` ·
`05_gold_recurring_buyers_jan_mar.py` · `pipeline_config.py` · `expected_counts.json` · `databricks.yml` ·
`resources/raw_to_gold_job.yml` · `tests/test_pipeline_static.py`
