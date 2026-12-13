# Databricks notebook source
# MAGIC %md
# MAGIC # 03 Evaluate ONE trial
# MAGIC Parameters: `split_id`, `round`, `trial_id`. Reads that trial's saved Top20 recommendations plus the
# MAGIC split's holdout targets and train history, computes the Round 1 metrics (binary panels view/cart/
# MAGIC purchase/any_interaction full+known targets at K 5/10/20, purchase_fixed, graded NDCG, extended
# MAGIC subgroup panels, recommendation mix/coverage) with the same functions, and appends long-format rows to
# MAGIC `als_trial_results` plus one wide row to `als_trial_results_summary`. Refuses duplicates.

# COMMAND ----------
import json, os, sys, time
sys.path.append(os.getcwd())
import als_parallel_lib as L
from pyspark.sql import functions as F

for w, d in (('split_id', L.CHRONO_SPLIT_ID), ('round', ''), ('trial_id', ''), ('job_run_id', ''), ('task_run_id', ''), ('dry_run_compare', 'false')):
    dbutils.widgets.text(w, d)
dry_run = dbutils.widgets.get('dry_run_compare').lower() == 'true'  # recompute + compare with saved rows, write nothing
split_id = dbutils.widgets.get('split_id'); round_label = dbutils.widgets.get('round'); trial_id = dbutils.widgets.get('trial_id')
job_run_id = dbutils.widgets.get('job_run_id') or None; task_run_id = dbutils.widgets.get('task_run_id') or None
if not (L.ID_RE.fullmatch(round_label) and L.ID_RE.fullmatch(trial_id)):
    raise ValueError('round and trial_id required')
spark.conf.set('spark.sql.session.timeZone', 'UTC')
names, meta = L.load_split_metadata(spark, split_id)
expected = meta['expected_counts']
shared = L.shared_table_names()
for key in ('results', 'results_summary'):
    n = L.trial_row_count(spark, shared[key], split_id, round_label, trial_id)
    if n and not dry_run:
        raise RuntimeError('Refusing: %s already has %d rows for (%s, %s, %s)' % (shared[key], n, split_id, round_label, trial_id))
started_at = L.utc(); started = time.perf_counter(); timings = {}
train_rows = spark.table(shared['train_runs']).where(L.trial_filter(split_id, round_label, trial_id)).collect()
if len(train_rows) != 1:
    raise RuntimeError('Expected exactly one train run row, found %d' % len(train_rows))
train_row = train_rows[0].asDict()

# COMMAND ----------
# Load recommendations, holdout targets, train history via Arrow (toPandas) + numpy grouping.
# (v1 used Row collects of collect_set arrays + a semi-join on a 34,848-row local DataFrame: ~465 s.)
import numpy as np
load_t = {}
t = time.perf_counter(); t0 = t
pdf = (spark.table(shared['recommendations']).where(L.trial_filter(split_id, round_label, trial_id))
       .select('user_id', 'rank', 'product_id').toPandas())
load_t['recs_topandas_seconds'] = time.perf_counter() - t; t = time.perf_counter()
recs = L.recs_from_arrays(pdf['user_id'].to_numpy(np.int64), pdf['rank'].to_numpy(np.int64), pdf['product_id'].to_numpy(np.int64))
assert len(recs) == expected['holdout_active_users']
load_t['recs_build_seconds'] = time.perf_counter() - t; t = time.perf_counter()
tp = (spark.table(names['holdout_targets']).where(F.col('split_id') == split_id)
      .select('event_type', 'user_id', 'product_id', 'event_count').toPandas())
load_t['targets_topandas_seconds'] = time.perf_counter() - t; t = time.perf_counter()
assert int(tp['event_count'].sum()) == expected['holdout_events']
by_event = {}
for e in L.EVENTS:
    sub = tp[tp['event_type'] == e]
    by_event[e] = L.group_sets(sub['user_id'].to_numpy(np.int64), sub['product_id'].to_numpy(np.int64))
assert set(tp['event_type'].unique()) <= set(L.EVENTS)
active = set().union(*[set(v) for v in by_event.values()])
assert active == set(recs), 'recommended users != holdout-active users'
load_t['targets_build_seconds'] = time.perf_counter() - t; t = time.perf_counter()
hp = (spark.table(names['train_history']).where(F.col('split_id') == split_id)
      .select('user_id', 'product_id', 'purchased').toPandas())
load_t['history_topandas_seconds'] = time.perf_counter() - t; t = time.perf_counter()
h_users = hp['user_id'].to_numpy(np.int64); h_items = hp['product_id'].to_numpy(np.int64); h_purch = hp['purchased'].to_numpy(bool)
catalog = set(np.unique(h_items).tolist())
assert len(catalog) == expected['train_items'] and len(hp) == expected['train_pairs']
active_arr = np.fromiter(active, dtype=np.int64)
keep = np.isin(h_users, active_arr)
seen = L.group_sets(h_users[keep], h_items[keep])
purchased = L.group_sets(h_users[keep & h_purch], h_items[keep & h_purch])
history = {u: {'seen': seen[u], 'purchased': purchased.get(u, set())} for u in seen}
assert set(history) == active
load_t['history_build_seconds'] = time.perf_counter() - t
timings['load_seconds'] = time.perf_counter() - t0
timings['load_breakdown'] = load_t
del pdf, tp, hp

# COMMAND ----------
t = time.perf_counter()
metrics, ext = L.compute_metrics(recs, by_event, history, catalog)
timings['metric_seconds'] = time.perf_counter() - t
rows = L.flatten_results(metrics, ext)
L.index_rows(rows)  # asserts unique keys

# COMMAND ----------
if dry_run:  # diagnostic only: compare against already-saved rows, no writes
    saved = [r.asDict() for r in spark.table(shared['results']).where(L.trial_filter(split_id, round_label, trial_id))
             .select(*L.LONG_COLUMNS).collect()]
    diff = L.compare_rows(saved, rows)
    timings['notebook_wall_seconds'] = time.perf_counter() - started
    dbutils.notebook.exit(json.dumps({'status': 'dry_run_compared', 'trial_id': trial_id, 'saved_rows': len(saved),
                                      'recomputed_rows': len(rows), 'comparison': diff, 'timings': timings}))

# COMMAND ----------
t = time.perf_counter()
train_timings = train_row['timings_json']
for key in ('results', 'results_summary'):
    assert L.trial_row_count(spark, shared[key], split_id, round_label, trial_id) == 0, 'concurrent duplicate'
long_schema = 'metric_family STRING, panel STRING, outcome STRING, k INT, metric STRING, value DOUBLE, evaluated_users BIGINT'
eval_timings = dict(timings, notebook_wall_before_write_seconds=time.perf_counter() - started)
(spark.createDataFrame([tuple(r[c] for c in L.LONG_COLUMNS) for r in rows], long_schema)
     .select(F.lit(split_id).alias('split_id'), F.lit(round_label).alias('round'), F.lit(trial_id).alias('trial_id'),
             F.lit(train_row['config_json']).alias('config_json'), *L.LONG_COLUMNS,
             F.lit(train_row['train_job_run_id']).cast('string').alias('train_job_run_id'),
             F.lit(job_run_id).cast('string').alias('eval_job_run_id'), F.lit(task_run_id).cast('string').alias('eval_task_run_id'),
             F.lit(train_timings).alias('train_timings_json'), F.lit(json.dumps(eval_timings)).alias('eval_timings_json'),
             F.current_timestamp().alias('created_at'))
     .write.format('delta').mode('append').saveAsTable(shared['results']))
headline = L.summary_metrics(metrics, ext)
train_seconds = json.loads(train_timings).get('notebook_wall_seconds')
summary_schema = ('split_id STRING, round STRING, trial_id STRING, config_json STRING, headline_json STRING, metrics_json STRING, '
                  'train_job_run_id STRING, eval_job_run_id STRING, train_seconds DOUBLE, eval_seconds DOUBLE')
(spark.createDataFrame([(split_id, round_label, trial_id, train_row['config_json'], json.dumps(headline, allow_nan=False),
                         L.metrics_json(metrics, ext), train_row['train_job_run_id'], job_run_id, train_seconds,
                         time.perf_counter() - started)], summary_schema)
     .withColumn('created_at', F.current_timestamp())
     .write.format('delta').mode('append').saveAsTable(shared['results_summary']))
written = L.trial_row_count(spark, shared['results'], split_id, round_label, trial_id)
assert written == len(rows), (written, len(rows))
assert L.trial_row_count(spark, shared['results_summary'], split_id, round_label, trial_id) == 1
timings['write_seconds'] = time.perf_counter() - t
timings['notebook_wall_seconds'] = time.perf_counter() - started
eval_result = {'status': 'completed', 'split_id': split_id, 'round': round_label, 'trial_id': trial_id,
               'result_rows': len(rows), 'headline': headline, 'timings': timings, 'started_at_utc': started_at}
print(json.dumps(eval_result))

# COMMAND ----------
dbutils.notebook.exit(json.dumps(eval_result))
