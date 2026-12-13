# Databricks notebook source
# MAGIC %md
# MAGIC # 02 Train + recommend ONE trial
# MAGIC Parameters: `split_id`, `round`, `trial_id`, optional `config_json` (if empty, read from `als_trial_configs`). Reads the
# MAGIC split's prep tables (train events + metadata incl. recency reference) — no split logic here.
# MAGIC Builds weighted/decayed/compressed strengths, ONE ALS fit, exact Top20 (score desc, product_id asc)
# MAGIC for every holdout-active user, appends them to `als_trial_recommendations` and one row to
# MAGIC `als_trial_train_runs`. Refuses if (split_id, round, trial_id) already exists in either table.

# COMMAND ----------
import hashlib, json, os, platform, re, sys, time
sys.path.append(os.getcwd())
import numpy as np
import als_parallel_lib as L
from pyspark.sql import functions as F
from pyspark.ml.recommendation import ALS

for w, d in (('split_id', L.CHRONO_SPLIT_ID), ('round', ''), ('trial_id', ''), ('config_json', ''),
             ('job_run_id', ''), ('task_run_id', '')):
    dbutils.widgets.text(w, d)
split_id = dbutils.widgets.get('split_id'); round_label = dbutils.widgets.get('round')
trial_id = dbutils.widgets.get('trial_id'); job_run_id = dbutils.widgets.get('job_run_id') or None
task_run_id = dbutils.widgets.get('task_run_id') or None
if not L.ID_RE.fullmatch(round_label):
    raise ValueError('round label required (letters/digits/_.-)')
config_text = dbutils.widgets.get('config_json')
config_source = 'job_parameter'
if not config_text.strip():  # settings registered in als_trial_configs (one row per round + trial_id)
    if not L.ID_RE.fullmatch(trial_id):
        raise ValueError('trial_id required')
    cfg_rows = spark.table(L.CONFIGS_TABLE).where((F.col('round') == round_label) & (F.col('trial_id') == trial_id)).select('config_json').collect()
    if len(cfg_rows) != 1:
        raise RuntimeError('Expected exactly one %s row for (%s, %s); found %d' % (L.CONFIGS_TABLE, round_label, trial_id, len(cfg_rows)))
    config_text = cfg_rows[0].config_json; config_source = L.CONFIGS_TABLE
spec = L.parse_spec(config_text)
if spec['trial_id'] != trial_id:
    raise ValueError('trial_id parameter %r != config trial_id %r' % (trial_id, spec['trial_id']))
config_json = L.spec_json(spec); config_sha = hashlib.sha256(config_json.encode()).hexdigest()
spark.conf.set('spark.sql.session.timeZone', 'UTC')
names, meta = L.load_split_metadata(spark, split_id)
expected = meta['expected_counts']
c = L.build_config(spec, recency_reference_utc=meta['recency_reference_utc'])
shared = L.shared_table_names()
for key in ('recommendations', 'train_runs'):
    n = L.trial_row_count(spark, shared[key], split_id, round_label, trial_id)
    if n:
        raise RuntimeError('Refusing: %s already has %d rows for (%s, %s, %s)' % (shared[key], n, split_id, round_label, trial_id))
started_at = L.utc(); started = time.perf_counter(); timings = {}
print(json.dumps({'split_id': split_id, 'round': round_label, 'trial_id': trial_id, 'config': spec, 'config_source': config_source,
                  'recency_reference_utc': meta['recency_reference_utc']}))

# COMMAND ----------
# Preparation: strengths from the split's TRAIN events (same formula and projection as Round 1)
t = time.perf_counter()
train = spark.table(names['train_events']).where(F.col('split_id') == split_id).select('user_id', 'product_id', 'event_type', 'event_time')
pairs = L.prepare_strengths(train, c)
strength = pairs.agg(F.count('*').alias('matrix_rows'), F.countDistinct('user_id').alias('training_users'), F.countDistinct('product_id').alias('training_items'),
    F.min('interaction_strength').alias('min_strength'), F.max('interaction_strength').alias('max_strength'), F.avg('interaction_strength').alias('mean_strength'),
    F.sum(F.when(F.col('interaction_strength') <= 0, 1).otherwise(0)).alias('nonpositive_strength'),
    F.sum(F.when(F.col('interaction_strength').isNull() | F.isnan('interaction_strength') | (F.abs(F.col('interaction_strength')) == float('inf')), 1).otherwise(0)).alias('nonfinite_strength'),
    *[F.sum(e + '_count').alias(e + '_events') for e in ('view', 'cart', 'purchase')]).first().asDict()
assert (strength['matrix_rows'], strength['training_users'], strength['training_items']) == (expected['train_pairs'], expected['train_users'], expected['train_items']), strength
assert strength['nonpositive_strength'] == strength['nonfinite_strength'] == 0
assert sum(strength[e + '_events'] for e in ('view', 'cart', 'purchase')) == expected['train_events']
train_users = {r.user_id for r in pairs.select('user_id').distinct().collect()}
train_items = {r.product_id for r in pairs.select('product_id').distinct().collect()}
active_ids = {r.user_id for r in spark.table(names['holdout_targets']).where(F.col('split_id') == split_id).select('user_id').distinct().collect()}
assert len(active_ids) == expected['holdout_active_users'] and active_ids <= train_users
timings['preparation_seconds'] = time.perf_counter() - t

# COMMAND ----------
# One ALS fit
estimator = ALS(userCol='user_id', itemCol='product_id', ratingCol='interaction_strength', **c['als']['parameters'])
effective = {p.name: v for p, v in estimator.extractParamMap().items()}
for key, value in c['als']['parameters'].items():
    assert effective[key] == value, (key, effective[key], value)
t = time.perf_counter()
projection = pairs.selectExpr('CAST(user_id AS INT) user_id', 'CAST(product_id AS INT) product_id', 'interaction_strength')
model = estimator.fit(projection)
timings['fit_seconds'] = time.perf_counter() - t

# COMMAND ----------
# Factors + exact Top20 (Round 1 batching and tie-breaking)
t = time.perf_counter(); urows = model.userFactors.collect(); vrows = model.itemFactors.collect()
timings['factor_collect_seconds'] = time.perf_counter() - t
assert len(urows) == len(train_users) and len(vrows) == len(train_items)
t = time.perf_counter()
rank = c['als']['parameters']['rank']
uids, U = L.factor_matrix([(r.id, r.features) for r in urows], rank, sorted(train_users))
vids, V = L.factor_matrix([(r.id, r.features) for r in vrows], rank, sorted(train_items))
timings['matrix_construction_seconds'] = time.perf_counter() - t
del urows, vrows
t = time.perf_counter()
selected, topids, scores, scoring = L.topk_all_users(U, uids, V, vids, active_ids)
timings['recommendation_seconds'] = time.perf_counter() - t
assert topids.shape == (len(active_ids), L.TOP_K) and set(np.unique(topids).tolist()) <= train_items
coverage = {str(k): {'recommended_unique_items': int(len(np.unique(topids[:, :k]))), 'fraction': len(np.unique(topids[:, :k])) / len(V)} for k in (5, 10, 20)}

# COMMAND ----------
# Append recommendations + train-run row, then read back exactly
import pandas as pd
t = time.perf_counter()
n_users = len(selected)
pdf = pd.DataFrame({'user_id': np.repeat(selected, L.TOP_K).astype('int64'),
                    'rank': np.tile(np.arange(1, L.TOP_K + 1, dtype=np.int32), n_users),
                    'product_id': topids.reshape(-1).astype('int64'),
                    'score': scores.reshape(-1).astype('float32')})
for key in ('recommendations', 'train_runs'):  # re-check just before writing
    assert L.trial_row_count(spark, shared[key], split_id, round_label, trial_id) == 0, 'concurrent duplicate'
recs_df = (spark.createDataFrame(pdf, 'user_id BIGINT, rank INT, product_id BIGINT, score FLOAT')
           .select(F.lit(split_id).alias('split_id'), F.lit(round_label).alias('round'), F.lit(trial_id).alias('trial_id'),
                   'user_id', 'rank', 'product_id', 'score', F.lit(config_sha).alias('config_sha256'),
                   F.lit(job_run_id).cast('string').alias('train_job_run_id'), F.lit(task_run_id).cast('string').alias('train_task_run_id'),
                   F.current_timestamp().alias('created_at')))
recs_df.write.format('delta').mode('append').saveAsTable(shared['recommendations'])
back = (spark.table(shared['recommendations']).where(L.trial_filter(split_id, round_label, trial_id))
        .select('user_id', 'rank', 'product_id', 'score').toPandas().sort_values(['user_id', 'rank']).reset_index(drop=True))
assert len(back) == len(pdf), 'recommendation readback row count'
assert (back['user_id'].to_numpy() == pdf['user_id'].to_numpy()).all() and (back['rank'].to_numpy() == pdf['rank'].to_numpy()).all()
assert (back['product_id'].to_numpy() == pdf['product_id'].to_numpy()).all()
assert (back['score'].to_numpy(np.float32) == pdf['score'].to_numpy(np.float32)).all(), 'float32 score readback mismatch'
timings['recommendation_write_seconds'] = time.perf_counter() - t
timings['notebook_wall_seconds'] = time.perf_counter() - started
details = {'split_metadata': {k: v for k, v in meta.items() if k not in ('created_at',)}, 'effective_config': c,
           'training_matrix': strength, 'catalog_coverage_at_k': coverage, 'scoring': scoring,
           'factor_counts': {'users': len(U), 'items': len(V)},
           'user_factors_sha256': hashlib.sha256(U.astype('<f4', copy=False).tobytes()).hexdigest(),
           'item_factors_sha256': hashlib.sha256(V.astype('<f4', copy=False).tobytes()).hexdigest(),
           'spark_version': spark.version, 'numpy_version': np.__version__, 'python_version': platform.python_version(),
           'model_uid': model.uid, 'recommendation_rows': int(len(pdf)), 'recommended_users': n_users}
run_schema = ('split_id STRING, round STRING, trial_id STRING, config_json STRING, config_sha256 STRING, train_job_run_id STRING, '
              'train_task_run_id STRING, started_at STRING, timings_json STRING, details_json STRING')
(spark.createDataFrame([(split_id, round_label, trial_id, config_json, config_sha, job_run_id, task_run_id, started_at,
                         json.dumps(timings), json.dumps(details, default=str, allow_nan=False))], run_schema)
     .select('split_id', 'round', 'trial_id', 'config_json', 'config_sha256', 'train_job_run_id', 'train_task_run_id',
             F.col('started_at').cast('timestamp').alias('started_at'), F.current_timestamp().alias('ended_at'),
             'timings_json', 'details_json', F.current_timestamp().alias('created_at'))
     .write.format('delta').mode('append').saveAsTable(shared['train_runs']))
assert L.trial_row_count(spark, shared['train_runs'], split_id, round_label, trial_id) == 1
train_result = {'status': 'completed', 'split_id': split_id, 'round': round_label, 'trial_id': trial_id,
                'config_sha256': config_sha, 'recommendation_rows': int(len(pdf)), 'timings': timings,
                'spark_version': spark.version, 'user_factors_sha256': details['user_factors_sha256'],
                'item_factors_sha256': details['item_factors_sha256']}
print(json.dumps(train_result))

# COMMAND ----------
dbutils.notebook.exit(json.dumps(train_result))
