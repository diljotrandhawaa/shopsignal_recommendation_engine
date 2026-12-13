# Databricks notebook source
# MAGIC %md
# MAGIC # 01 Prepare chronological ALS split `chrono_20200308` (run once per split)
# MAGIC ALL split logic lives here. Validates the frozen source (VERSION AS OF 1) and the Round 1
# MAGIC chronological split (train < 2020-03-08T09:02:43Z, holdout to 2020-04-01 exclusive), then writes four
# MAGIC create-only (`mode('error')`) Delta tables, each carrying a `split_id` column:
# MAGIC `als_<split_id>_v1_train_events`, `_holdout_targets`, `_train_history`, `_split_metadata` (written LAST).
# MAGIC 02/03 read only these tables + metadata (incl. recency reference), so another prepare variant
# MAGIC (e.g. random 80/20) that writes the same four tables under a new split_id plugs in unchanged.
# MAGIC Re-running: if all four exist with matching metadata it SKIPS; a partial set or mismatch stops.

# COMMAND ----------
import json, os, sys, time
sys.path.append(os.getcwd())
import als_parallel_lib as L
from pyspark.sql import functions as F

dbutils.widgets.text('split_id', L.CHRONO_SPLIT_ID)
dbutils.widgets.text('job_run_id', '')
split_id = dbutils.widgets.get('split_id')
if split_id != L.CHRONO_SPLIT_ID:
    raise ValueError('This prepare notebook only builds split %s; write a separate prepare variant for %r' % (L.CHRONO_SPLIT_ID, split_id))
spark.conf.set('spark.sql.session.timeZone', 'UTC')
names = L.prep_table_names(split_id)
expected_meta = L.chrono_split_metadata()
expected = L.CHRONO_EXPECTED
started = time.perf_counter()
shared = L.ensure_shared_tables(spark)
exists = {n: spark.catalog.tableExists(n) for n in names.values()}
print(json.dumps({'shared_tables': shared, 'prep_tables_exist': exists}))

# COMMAND ----------
def check_existing():
    rows = spark.table(names['split_metadata']).collect()
    if len(rows) != 1:
        raise RuntimeError('split_metadata must hold exactly one row; found %d' % len(rows))
    row = rows[0].asDict()
    got = {k: row.get(k) for k in expected_meta}
    if got != expected_meta:
        raise RuntimeError('Existing prep tables have DIFFERENT metadata; refusing. got=%s expected=%s' % (got, expected_meta))
    actual = {k: spark.table(names[k]).count() for k in ('train_events', 'holdout_targets', 'train_history')}
    stored = {k: row[k + '_rows'] for k in actual}
    if actual != stored:
        raise RuntimeError('Existing prep table row counts %s differ from metadata %s; refusing' % (actual, stored))
    return {'status': 'skipped_existing_matching', 'split_id': split_id, 'tables': names, 'row_counts': actual,
            'prepared_by_job_run_id': row['prep_job_run_id'], 'seconds': time.perf_counter() - started}

if all(exists.values()):
    skip_result = check_existing()
elif any(exists.values()):
    raise RuntimeError('Partial prep table set %s; refusing to overwrite or complete silently' % exists)
else:
    skip_result = None

# COMMAND ----------
if skip_result is None:
    t = time.perf_counter()
    events = L.read_source(spark)
    counts = L.validate_chrono_source(events)
    train, holdout = L.chrono_split_events(events)
    history_df = train.groupBy('user_id', 'product_id').agg(
        (F.max(F.when(F.col('event_type') == 'purchase', 1).otherwise(0)) == 1).alias('purchased'),
        F.count('*').alias('event_count'))
    targets_df = holdout.groupBy('user_id', 'event_type', 'product_id').agg(F.count('*').alias('event_count'))
    hstats = history_df.agg(F.count('*').alias('rows'), F.countDistinct('user_id').alias('users'),
                            F.countDistinct('product_id').alias('items'), F.sum('event_count').alias('events')).first().asDict()
    tstats = targets_df.agg(F.count('*').alias('rows'), F.countDistinct('user_id').alias('users'),
                            F.sum('event_count').alias('events')).first().asDict()
    assert (hstats['rows'], hstats['users'], hstats['items'], hstats['events']) == (
        expected['train_pairs'], expected['train_users'], expected['train_items'], expected['train_events']), hstats
    assert (tstats['users'], tstats['events']) == (expected['holdout_active_users'], expected['holdout_events']), tstats
    assert targets_df.select('user_id').distinct().join(history_df.select('user_id').distinct(), 'user_id', 'left_anti').count() == 0, \
        'holdout user without training history'
    purchase_users = targets_df.where(F.col('event_type') == 'purchase').select('user_id').distinct().count()
    known_purchase_users = (targets_df.where(F.col('event_type') == 'purchase')
                            .join(history_df.select('product_id').distinct(), 'product_id', 'left_semi')
                            .select('user_id').distinct().count())
    assert (purchase_users, known_purchase_users) == (expected['purchase_positive_users'], expected['known_purchase_positive_users'])
    validation_seconds = time.perf_counter() - t

    t = time.perf_counter()
    sid = F.lit(split_id)
    # create-only writes; split_metadata is written LAST so its presence means the set is complete
    train.select(sid.alias('split_id'), 'user_id', 'product_id', 'event_type', 'event_time') \
        .write.format('delta').mode('error').saveAsTable(names['train_events'])
    targets_df.select(sid.alias('split_id'), 'user_id', 'event_type', 'product_id', 'event_count') \
        .write.format('delta').mode('error').saveAsTable(names['holdout_targets'])
    history_df.select(sid.alias('split_id'), 'user_id', 'product_id', 'purchased', 'event_count') \
        .write.format('delta').mode('error').saveAsTable(names['train_history'])
    row_counts = {'train_events': spark.table(names['train_events']).count(),
                  'holdout_targets': spark.table(names['holdout_targets']).count(),
                  'train_history': spark.table(names['train_history']).count()}
    assert row_counts == {'train_events': expected['train_events'], 'holdout_targets': tstats['rows'], 'train_history': hstats['rows']}, row_counts
    meta_schema = L.SPLIT_METADATA_SCHEMA + ', train_events_rows BIGINT, holdout_targets_rows BIGINT, train_history_rows BIGINT, source_counts_json STRING, prep_job_run_id STRING'
    meta = dict(expected_meta, train_events_rows=row_counts['train_events'], holdout_targets_rows=row_counts['holdout_targets'],
                train_history_rows=row_counts['train_history'], source_counts_json=json.dumps(counts, sort_keys=True),
                prep_job_run_id=dbutils.widgets.get('job_run_id') or None)
    cols = [c.strip().split(' ')[0] for c in meta_schema.split(',')]
    (spark.createDataFrame([tuple(meta[c] for c in cols)], meta_schema)
         .withColumn('created_at', F.current_timestamp())
         .write.format('delta').mode('error').saveAsTable(names['split_metadata']))
    write_seconds = time.perf_counter() - t
    assert spark.table(names['split_metadata']).count() == 1
    prep_result = {'status': 'created', 'split_id': split_id, 'tables': names, 'row_counts': row_counts,
                   'source_counts': counts, 'history_stats': hstats, 'target_stats': tstats,
                   'purchase_positive_users': purchase_users, 'known_purchase_positive_users': known_purchase_users,
                   'timings': {'validation_seconds': validation_seconds, 'write_seconds': write_seconds,
                               'total_seconds': time.perf_counter() - started}}
else:
    prep_result = skip_result
print(json.dumps(prep_result, default=str))

# COMMAND ----------
dbutils.notebook.exit(json.dumps(prep_result, default=str))
