# data_pipeline – ingestion and transformation (Jessica Velo)

Raw S3 files → Bronze → Silver → Gold on Databricks with Unity Catalog. The **main code** is the packaged, parameterized
job in `pipelines/raw_to_gold/`. The folders `bronze/`, `silver/` and `gold/` hold the original notebooks that actually
produced our tables; the packaged notebooks were copied from them and are static-tested against them (they have not
yet been re-run end to end on Databricks).

## Files

| Path | What it does |
|---|---|
| `setup/S3_UNITY_CATALOG_SETUP.md` | How the raw S3 bucket is exposed to Databricks (IAM role → storage credential → external location), names only |
| `pipelines/raw_to_gold/01_bronze_load.py` | Loads the 7 monthly CSVs into one raw, all-string Delta table per month |
| `pipelines/raw_to_gold/02_silver_events.py` | Stacks months into `silver.events` (user_id, product_id, event_type, event_time UTC), with fixture checks and a rejects table |
| `pipelines/raw_to_gold/03_silver_dedup.py` | Removes rapid repeats: views within 5 s, cart/purchase within 10 s of the previous same action on the same product |
| `pipelines/raw_to_gold/04_gold_filter_days.py` | Drops four anomalous UTC days (2019-11-15, 2020-01-02, 2020-04-20, 2020-04-21) |
| `pipelines/raw_to_gold/05_gold_recurring_buyers_jan_mar.py` | Keeps Jan–Mar 2020 events of customers who purchased in each of Jan, Feb and Mar |
| `pipelines/raw_to_gold/pipeline_config.py` | Shared widget defaults / parameters for all five notebooks |
| `pipelines/raw_to_gold/expected_counts.json` | Row counts from our recorded runs, printed next to each stage's output |
| `pipelines/raw_to_gold/databricks.yml`, `resources/raw_to_gold_job.yml` | Databricks Asset Bundle + 5-task job definition |
| `pipelines/raw_to_gold/tests/test_pipeline_static.py` | Stdlib-only static tests (compares packaged notebooks with the originals in `bronze/ silver/ gold/`) |
| `pipelines/raw_to_gold/README.md` | Full stage-by-stage documentation and run instructions |
| `bronze/load_bronze.py`, `bronze/bronze_load_receipt.json` | Original Bronze load notebook + its row-count receipt |
| `silver/load_silver_events.py`, `silver/dedup_silver_events.py`, `silver/silver_report.json` | Original Silver load and dedup notebooks + load report |
| `gold/filter_events.py`, `gold/recurring_buyers_jan_mar.py` | Original day filter and Jan–Mar recurring-buyer cohort notebooks |
| `gold/*_run/execution_receipt.json` | Run receipts used by the static tests (workspace host/user replaced with placeholders) |
| `profiling/profile_bronze.py` | Bronze profiling notebook (per-column nulls, distinct counts, value checks) |
| `profiling/profiling_v2/profiling_v2.py` | Combined data-quality profiling (schema, semantic and relationship checks across months) |
| `profiling/profiling_v2/verified_summary.json` | Small summary of the verified profiling run |
| `profiling/profiling_v2/tests/` | Pure-Python oracle and unit tests for the profiling rules, plus acceptance checklist |

**Original vs packaged:** the originals are kept because they are the code that actually ran and because the static
test checks the packaged notebooks against them. The packaged notebooks only add widgets, version pinning and
read-back checks (see "Deviations from the originals" in `pipelines/raw_to_gold/README.md`).

## Run

```
cd data_pipeline/pipelines/raw_to_gold
databricks bundle validate -t dev
databricks bundle deploy -t dev --var="catalog=<catalog>" --var="source_path=<s3-or-volume-path>" --var="silver_report_path="
databricks bundle run raw_to_gold -t dev
```

Local static test (stdlib only): `python data_pipeline/pipelines/raw_to_gold/tests/test_pipeline_static.py`.

Expected final output: `<catalog>.gold.events_jan_mar_recurring_buyers` with 7,734,928 events, 39,898 users and
194,756 products.
