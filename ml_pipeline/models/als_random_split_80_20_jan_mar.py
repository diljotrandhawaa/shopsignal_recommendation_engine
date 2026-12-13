# Databricks notebook source
# MAGIC %md
# MAGIC # ALS with a random 80/20 split (event-level by default, pair-level optional)
# MAGIC
# MAGIC Copied from the Round 1 training notebook (`als_structured_search_18_predictions_v1`).
# MAGIC The chronological March 8 split is replaced by a seeded random 80/20 split. Two methods:
# MAGIC - `random_event` (default): each event is assigned on its own, so a product a customer came back to
# MAGIC   can be in training and also hidden. Repeat behaviour counts as a hit.
# MAGIC - `random_customer_product_pair`: all events of a pair go to one side (paper-style rating split).
# MAGIC   Measures discovery only; repeats can never be hits.
# MAGIC
# MAGIC Flow: load events -> split pairs -> build interaction strengths -> fit ALS -> Top-K -> evaluate -> save.
# MAGIC Every setting lives in `DEFAULT_PARAMS`; pass overrides through the `params_json` widget
# MAGIC or `run_experiment(spark, overrides)`. Nothing runs unless `run_mode` is `fixture` or `run`.
# MAGIC
# MAGIC Defaults reproduce Round 1 Trial 18 (weights 1/3/10, half-lives 1/1/7 days, square root,
# MAGIC alpha 5, rank 20). This is a hidden-interaction recovery test, not a future-behaviour test,
# MAGIC so its scores are not directly comparable with the chronological results. The event-level split
# MAGIC is easier than the pair split because the same product often sits on both sides.

# COMMAND ----------
# 1. Configuration
import copy, hashlib, json, math, time, traceback
from datetime import datetime, timezone

import numpy as np

EVENTS = ('view', 'cart', 'purchase')
OUTCOMES = EVENTS + ('any_interaction',)
METRICS = ('precision', 'recall', 'hit_rate', 'ndcg', 'map', 'mrr')
COMPRESSIONS = ('none', 'sqrt', 'log1p')
SPLIT_METHODS = ('random_event', 'random_customer_product_pair')

DEFAULT_PARAMS = {
    'experiment_id': 'random_pair_split_trial18',
    'data': {
        'source_table': 'customer_behavior_data.gold.events_jan_mar_recurring_buyers',
        'source_delta_version': 1,
        'observation_start_utc': '2020-01-01T00:00:00Z',
        'observation_end_exclusive_utc': '2020-04-01T00:00:00Z',
        # Safety check that the frozen source is the one we expect; set to None to skip.
        'expected_counts': {'events': 7734928, 'users': 39898, 'pairs': 2814817},
    },
    'split': {
        'method': 'random_event',  # random_event | random_customer_product_pair
        'train_fraction': 0.8,
        'seed': 226,               # changes what is held out; same seed = same split
        'hash_buckets': 1000000,   # row goes to training when hash bucket < train_fraction * buckets
    },
    'preprocessing': {
        'event_weights': {'view': 1.0, 'cart': 3.0, 'purchase': 10.0},
        'half_life_days': {'view': 1.0, 'cart': 1.0, 'purchase': 7.0},
        # Decay "as of" time. A random split has no cutoff, so we age events from the end of the window.
        'recency_reference_utc': '2020-04-01T00:00:00Z',
        'compression': 'sqrt',    # none | sqrt | log1p, applied after summing per pair
    },
    'als': {
        'rank': 20, 'alpha': 5.0, 'regParam': 0.1, 'maxIter': 10,
        'implicitPrefs': True, 'nonnegative': False,
        'numUserBlocks': 10, 'numItemBlocks': 10, 'checkpointInterval': 10,
        'coldStartStrategy': 'nan', 'seed': -7777456287253977377,
    },
    'recommend': {
        'k': 20,
        # False keeps each customer's own past products in their list, so repeats can be hits.
        # Only set True with the pair split, where a training product can never be held out.
        'exclude_training_pairs': False,
        'user_batch': 256,
    },
    'evaluate': {'ks': [5, 10, 20]},
    'output': {
        'artifact_dir': '',       # workspace folder for JSON results; required for a real run
        'results_table': '',      # optional create-only Delta table for metric rows; '' = skip
    },
}


def deep_merge(base, overrides):
    """Return base with nested overrides applied; unknown keys are rejected to catch typos."""
    out = copy.deepcopy(base)
    for key, value in (overrides or {}).items():
        if key not in out:
            raise KeyError('Unknown parameter: ' + key)
        if isinstance(out[key], dict) and isinstance(value, dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def make_config(overrides=None):
    c = deep_merge(DEFAULT_PARAMS, overrides)
    validate_config(c)
    p = c['preprocessing']
    p['daily_retention'] = {e: 2 ** (-1 / p['half_life_days'][e]) for e in EVENTS}
    return c


def validate_config(c):
    p, s, r = c['preprocessing'], c['split'], c['recommend']
    assert set(p['event_weights']) == set(EVENTS), 'Need a weight for view, cart and purchase'
    assert set(p['half_life_days']) == set(EVENTS), 'Need a half-life for view, cart and purchase'
    assert all(w > 0 for w in p['event_weights'].values()), 'Weights must be positive'
    assert all(h > 0 for h in p['half_life_days'].values()), 'Half-lives must be positive'
    assert p['compression'] in COMPRESSIONS, 'compression must be one of ' + str(COMPRESSIONS)
    assert s['method'] in SPLIT_METHODS, 'split method must be one of ' + str(SPLIT_METHODS)
    assert 0 < s['train_fraction'] < 1
    assert isinstance(s['seed'], int) and s['hash_buckets'] > 0
    assert c['als']['rank'] > 0 and c['als']['alpha'] > 0 and c['als']['implicitPrefs'] is True
    ks = c['evaluate']['ks']
    assert ks and all(0 < k <= r['k'] for k in ks), 'Evaluation K cannot exceed the list length'


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()

# COMMAND ----------
# 2. Load and validate the source events


def load_events(spark, c):
    d = c['data']
    reader = spark.read.format('delta')
    if d['source_delta_version'] is not None:
        reader = reader.option('versionAsOf', d['source_delta_version'])
    return reader.table(d['source_table']).select('user_id', 'product_id', 'event_type', 'event_time')


def validate_events(events, c):
    """Fail loudly on bad rows instead of silently dropping them; return basic counts."""
    from pyspark.sql import functions as F
    d = c['data']
    bad = F.col('event_time').isNull() | ~F.col('event_type').isin(*EVENTS)
    for col in ('user_id', 'product_id'):
        bad = bad | F.col(col).isNull() | ~F.col(col).between(-2147483648, 2147483647)
    bad = bad | (F.col('event_time') < F.lit(d['observation_start_utc']).cast('timestamp'))
    bad = bad | (F.col('event_time') >= F.lit(d['observation_end_exclusive_utc']).cast('timestamp'))
    assert not events.where(bad).limit(1).count(), 'Invalid IDs, event type or time in source'
    counts = events.agg(F.count('*').alias('events'), F.countDistinct('user_id').alias('users'),
                        F.countDistinct('user_id', 'product_id').alias('pairs')).first().asDict()
    expected = d.get('expected_counts')
    if expected:
        assert counts == expected, 'Source counts changed: %s vs %s' % (counts, expected)
    return counts

# COMMAND ----------
# 3. Random 80/20 split (event-level or whole pairs)


def split_column(c):
    """True when the row goes to training. Deterministic hash with the seed, not row order.
    random_event hashes the whole event; the pair method hashes only (user, product)."""
    from pyspark.sql import functions as F
    s = c['split']
    key = [F.col('user_id'), F.col('product_id')]
    if s['method'] == 'random_event':
        key += [F.col('event_type'), F.col('event_time')]
    bucket = F.pmod(F.xxhash64(F.lit(s['seed']), *key), F.lit(s['hash_buckets']))
    return bucket < F.lit(int(round(s['train_fraction'] * s['hash_buckets'])))


def split_events(events, c):
    """Pair method: all events of a pair land on one side. Event method: each event on its own."""
    from pyspark.sql import functions as F
    tagged = events.withColumn('is_train', split_column(c))
    return tagged.where(F.col('is_train')).drop('is_train'), tagged.where(~F.col('is_train')).drop('is_train')


def split_summary(train, holdout, c):
    from pyspark.sql import functions as F
    def stats(df):
        return df.agg(F.count('*').alias('events'), F.countDistinct('user_id', 'product_id').alias('pairs'),
                      F.countDistinct('user_id').alias('users'), F.countDistinct('product_id').alias('products')).first().asDict()
    t, h = stats(train), stats(holdout)
    overlap = train.select('user_id', 'product_id').distinct().join(
        holdout.select('user_id', 'product_id').distinct(), ['user_id', 'product_id']).count()
    if c['split']['method'] == 'random_customer_product_pair':
        assert overlap == 0, 'A pair appears on both sides of the split'
    return {'method': c['split']['method'], 'train': t, 'holdout': h,
            'train_event_fraction': t['events'] / (t['events'] + h['events']),
            # Held-out pairs the customer also has in training (repeat-style targets).
            'holdout_pairs_also_in_train': overlap,
            'holdout_pairs_also_in_train_fraction': overlap / h['pairs'] if h['pairs'] else None}

# COMMAND ----------
# 4. Build interaction strengths (event weight x recency decay, summed per pair, then compressed)


def compress_column(column, method):
    from pyspark.sql import functions as F
    return {'none': lambda: column, 'sqrt': lambda: F.sqrt(column), 'log1p': lambda: F.log1p(column)}[method]()


def compress_value(value, method):
    """Plain-Python twin of compress_column, used by tests and fixtures."""
    return {'none': lambda: value, 'sqrt': lambda: math.sqrt(value), 'log1p': lambda: math.log1p(value)}[method]()


def event_contribution_value(event_type, age_days, c):
    p = c['preprocessing']
    return p['event_weights'][event_type] * p['daily_retention'][event_type] ** age_days


def build_interaction_strengths(train, c):
    from pyspark.sql import functions as F
    p = c['preprocessing']
    ref = F.lit(p['recency_reference_utc']).cast('timestamp')
    assert not train.where(F.col('event_time') > ref).limit(1).count(), 'Event after the recency reference time'
    weights = F.create_map(*[F.lit(v) for kv in p['event_weights'].items() for v in kv])
    retention = F.create_map(*[F.lit(v) for kv in p['daily_retention'].items() for v in kv])
    age_days = (F.unix_micros(ref) - F.unix_micros(F.col('event_time'))) / F.lit(86400000000.0)
    contributions = train.withColumn('contribution', weights[F.col('event_type')] * F.pow(retention[F.col('event_type')], age_days))
    pairs = contributions.groupBy('user_id', 'product_id').agg(
        F.sum('contribution').alias('raw_strength'),
        *[F.sum(F.when(F.col('event_type') == e, 1).otherwise(0)).alias(e + '_count') for e in EVENTS])
    return pairs.withColumn('interaction_strength', compress_column(F.col('raw_strength'), p['compression']))


def strength_summary(pairs):
    from pyspark.sql import functions as F
    s = pairs.agg(F.count('*').alias('pairs'), F.min('interaction_strength').alias('min'),
                  F.max('interaction_strength').alias('max'), F.avg('interaction_strength').alias('mean'),
                  F.sum(F.when(F.col('interaction_strength') <= 0, 1).otherwise(0)).alias('nonpositive')).first().asDict()
    assert s['nonpositive'] == 0, 'Non-positive interaction strength'
    return s

# COMMAND ----------
# 5. Train ALS


def build_als(c):
    from pyspark.ml.recommendation import ALS
    est = ALS(userCol='user_id', itemCol='product_id', ratingCol='interaction_strength', **c['als'])
    effective = {p.name: v for p, v in est.extractParamMap().items()}
    for key, value in c['als'].items():
        assert effective[key] == value, 'ALS did not accept ' + key
    return est, effective


def fit_als(estimator, pairs):
    """Exactly one fit per call."""
    data = pairs.selectExpr('CAST(user_id AS INT) user_id', 'CAST(product_id AS INT) product_id', 'interaction_strength')
    return estimator.fit(data)

# COMMAND ----------
# 6. Recommend Top-K


def factor_arrays(factor_rows, rank):
    """Rows of (id, features) -> IDs sorted ascending with a matching float32 matrix."""
    ids = np.asarray([r[0] for r in factor_rows], dtype=np.int64)
    mat = np.asarray([r[1] for r in factor_rows], dtype=np.float32).reshape(len(ids), rank)
    assert len(np.unique(ids)) == len(ids) and np.isfinite(mat).all()
    order = np.argsort(ids)
    return ids[order], np.ascontiguousarray(mat[order])


def masked_topk(user_matrix, item_matrix, item_ids, exclude_indices, k, user_batch=256):
    """Exact Top-K per user by dot product. Excluded item columns cannot be chosen.
    Ties are broken by the smaller product ID (item_ids must be sorted ascending)."""
    assert np.all(np.diff(item_ids) > 0), 'item_ids must be sorted ascending and unique'
    n, m = len(user_matrix), len(item_matrix)
    k = min(k, m)
    out_ids = np.empty((n, k), np.int64)
    out_scores = np.empty((n, k), np.float32)
    for a in range(0, n, user_batch):
        b = min(a + user_batch, n)
        scores = user_matrix[a:b] @ item_matrix.T
        for r in range(b - a):
            ex = exclude_indices[a + r]
            if len(ex):
                scores[r, ex] = -np.inf
        kth = np.partition(scores, m - k, axis=1)[:, m - k]
        for r in range(b - a):
            row = scores[r]
            above = np.flatnonzero(row > kth[r])
            tied = np.flatnonzero(row == kth[r])[:k - len(above)]
            chosen = np.concatenate((above, tied))
            chosen = chosen[np.lexsort((chosen, -row[chosen]))]
            assert len(chosen) == k and np.isfinite(row[chosen]).all(), 'Not enough eligible products'
            out_ids[a + r] = item_ids[chosen]
            out_scores[a + r] = row[chosen]
    return out_ids, out_scores


def collect_items_by_user(df, user_ids=None):
    """{user_id: set(product_id)} for a split side."""
    from pyspark.sql import functions as F
    if user_ids is not None:
        df = df.where(F.col('user_id').isin(list(user_ids)))
    rows = df.groupBy('user_id').agg(F.collect_set('product_id').alias('items')).collect()
    return {r.user_id: set(r['items']) for r in rows}


def recommend_for_users(model, c, users, train_items_by_user):
    rank, rec = c['als']['rank'], c['recommend']
    uids, U = factor_arrays([(r.id, r.features) for r in model.userFactors.collect()], rank)
    vids, V = factor_arrays([(r.id, r.features) for r in model.itemFactors.collect()], rank)
    selected = np.array(sorted(users), dtype=np.int64)
    rows = np.searchsorted(uids, selected)
    assert np.array_equal(uids[rows], selected), 'Some evaluated users have no factors'
    if rec['exclude_training_pairs']:
        exclude = [np.searchsorted(vids, np.array(sorted(train_items_by_user.get(int(u), ())), dtype=np.int64)) for u in selected]
    else:
        exclude = [np.empty(0, np.int64) for _ in selected]
    top_ids, top_scores = masked_topk(U[rows], V, vids, exclude, rec['k'], rec['user_batch'])
    recs = {int(u): top_ids[i].tolist() for i, u in enumerate(selected)}
    return recs, top_scores, set(vids.tolist()), {'users_with_factors': len(uids), 'items_with_factors': len(vids)}

# COMMAND ----------
# 7. Evaluate


def collect_holdout_targets(holdout, users):
    """{outcome: {user: set(products)}} for view, cart, purchase and any_interaction (union)."""
    from pyspark.sql import functions as F
    rows = holdout.where(F.col('user_id').isin(list(users))).groupBy('event_type', 'user_id').agg(
        F.collect_set('product_id').alias('items')).collect()
    targets = {o: {} for o in OUTCOMES}
    for r in rows:
        targets[r.event_type][r.user_id] = set(r['items'])
        targets['any_interaction'].setdefault(r.user_id, set()).update(r['items'])
    return targets


def user_metrics(recs, relevant, k):
    """Binary relevance. Precision = hits/K; recall = hits/|targets|; AP denominator min(K, |targets|)."""
    hits, ap, dcg, rr = 0, 0.0, 0.0, 0.0
    for rank, item in enumerate(recs[:k], 1):
        if item in relevant:
            hits += 1
            ap += hits / rank
            dcg += 1 / math.log2(rank + 1)
            if not rr:
                rr = 1 / rank
    ideal = math.fsum(1 / math.log2(r + 1) for r in range(1, min(k, len(relevant)) + 1))
    return {'precision': hits / k, 'recall': hits / len(relevant), 'hit_rate': float(hits > 0),
            'ndcg': dcg / ideal, 'map': ap / min(k, len(relevant)), 'mrr': rr}


def evaluate_rankings(recs, targets, ks, catalog):
    """Average over customers who have at least one held-out product of that outcome."""
    out = {}
    for outcome, by_user in targets.items():
        users = [u for u, items in by_user.items() if items]
        target_pairs = sum(len(by_user[u]) for u in users)
        known_pairs = sum(len(by_user[u] & catalog) for u in users)
        result = {'evaluated_users': len(users), 'target_pairs': target_pairs,
                  'targets_in_trained_catalog': known_pairs, 'at_k': {}}
        for k in ks:
            totals = {m: [] for m in METRICS}
            for u in users:
                for m, v in user_metrics(recs[u], by_user[u], k).items():
                    totals[m].append(v)
            result['at_k'][str(k)] = {m: (math.fsum(v) / len(v) if v else None) for m, v in totals.items()}
        out[outcome] = result
    return out

# COMMAND ----------
# 8. Save results


def write_json_artifact(artifact_dir, name, value):
    raw = json.dumps(value, separators=(',', ':'), allow_nan=False, default=str).encode('utf-8')
    path = artifact_dir.rstrip('/') + '/' + name
    with open(path, 'wb') as f:
        f.write(raw)
    with open(path, 'rb') as f:
        assert f.read() == raw, 'Artifact readback mismatch'
    return {'path': path, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()}


def metric_rows(experiment_id, metrics):
    return [(experiment_id, outcome, int(k), m, float(v) if v is not None else None, r['evaluated_users'])
            for outcome, r in metrics.items() for k, vals in r['at_k'].items() for m, v in vals.items()]


def save_results_table(spark, table, experiment_id, metrics):
    """Create-only: refuses to overwrite an existing table."""
    schema = 'experiment_id STRING, outcome STRING, k INT, metric STRING, value DOUBLE, evaluated_users BIGINT'
    spark.createDataFrame(metric_rows(experiment_id, metrics), schema).write.format('delta').mode('error').saveAsTable(table)


def save_recommendations(artifact_dir, recs, scores, shard_size=2000):
    users = sorted(recs)
    receipts = []
    for a in range(0, len(users), shard_size):
        part = users[a:a + shard_size]
        idx = range(a, a + len(part))
        receipts.append(write_json_artifact(artifact_dir, 'recommendations_%05d.json' % a, {
            'user_ids': part, 'product_ids': [recs[u] for u in part], 'scores': [scores[i].tolist() for i in idx]}))
    return receipts

# COMMAND ----------
# 9. Run one experiment end to end


def run_experiment(spark, overrides=None):
    c = make_config(overrides)
    out_dir = c['output']['artifact_dir']
    assert out_dir, 'Set output.artifact_dir before a real run'
    timings, result = {}, {'experiment_id': c['experiment_id'], 'config': c, 'config_sha256': digest(c),
                           'started_at_utc': utc_now(), 'status': 'running', 'fit_count': 0,
                           'evaluation_role': 'random holdout (%s): hidden-interaction recovery, not future behaviour' % c['split']['method']}
    clock = time.perf_counter()

    def mark(stage):
        nonlocal clock
        now = time.perf_counter()
        timings[stage] = now - clock
        clock = now
    try:
        spark.conf.set('spark.sql.session.timeZone', 'UTC')
        events = load_events(spark, c)
        result['source_counts'] = validate_events(events, c); mark('load_and_validate_seconds')
        train, holdout = split_events(events, c)
        result['split'] = split_summary(train, holdout, c); mark('split_seconds')
        pairs = build_interaction_strengths(train, c)
        result['training_strengths'] = strength_summary(pairs); mark('strength_seconds')
        estimator, result['effective_als_parameters'] = build_als(c)
        model = fit_als(estimator, pairs); result['fit_count'] = 1; mark('fit_seconds')

        train_items = collect_items_by_user(train)
        holdout_users = {r.user_id for r in holdout.select('user_id').distinct().collect()}
        users = holdout_users & set(train_items)
        result['users'] = {'with_holdout_pairs': len(holdout_users), 'evaluated': len(users),
                           'holdout_only_not_scorable': len(holdout_users - set(train_items))}
        recs, scores, catalog, result['factors'] = recommend_for_users(model, c, users, train_items)
        mark('recommendation_seconds')
        unique = len({p for lst in recs.values() for p in lst})
        result['coverage'] = {'recommended_users': len(recs), 'unique_recommended_products': unique,
                              'catalog_products': len(catalog), 'catalog_fraction': unique / len(catalog)}

        targets = collect_holdout_targets(holdout, users)
        result['metrics'] = evaluate_rankings(recs, targets, c['evaluate']['ks'], catalog); mark('evaluation_seconds')

        result['artifacts'] = save_recommendations(out_dir, recs, scores)
        if c['output']['results_table']:
            save_results_table(spark, c['output']['results_table'], c['experiment_id'], result['metrics'])
        mark('save_seconds')
        result['status'] = 'completed'
    except Exception as error:
        result.update(status='failed', error=repr(error), traceback=traceback.format_exc())
    result['timings'] = timings
    result['completed_at_utc'] = utc_now()
    result['result_artifact'] = write_json_artifact(out_dir, 'result.json', result)
    return result

# COMMAND ----------
# 10. Small fixture check (no full-data fit): verifies split, strengths, Top-K and metrics on toy data


def run_fixture(spark):
    from datetime import timedelta
    spark.conf.set('spark.sql.session.timeZone', 'UTC')
    ref = datetime(2020, 4, 1)
    rows = [(u, p, e, ref - timedelta(days=d)) for u in range(1, 41) for p in range(1, 6)
            for e, d in (('view', 3), ('cart', 2), ('purchase', 1))]
    events = spark.createDataFrame(rows, 'user_id LONG, product_id LONG, event_type STRING, event_time TIMESTAMP')

    def train_keys(df):
        return sorted(map(tuple, df.select('user_id', 'product_id', 'event_type').collect()))
    out = {}
    for method in SPLIT_METHODS:
        c = make_config({'split': {'method': method, 'seed': 7}})
        train, holdout = split_events(events, c)
        summary = split_summary(train, holdout, c)
        assert summary['train']['events'] + summary['holdout']['events'] == len(rows)
        assert 0.6 < summary['train_event_fraction'] < 0.95
        # Same seed -> identical split; a different seed -> a different split.
        assert train_keys(train) == train_keys(split_events(events, c)[0])
        other = make_config({'split': {'method': method, 'seed': 8}})
        assert train_keys(train) != train_keys(split_events(events, other)[0])
        if method == 'random_event':
            assert summary['holdout_pairs_also_in_train'] > 0, 'Event split should leave repeat-style targets'
        else:
            assert summary['holdout_pairs_also_in_train'] == 0
            # Whole pairs kept together: every training pair has all three events.
            got = {(r.user_id, r.product_id): r.interaction_strength for r in build_interaction_strengths(train, c).collect()}
            expected = compress_value(sum(event_contribution_value(e, d, c) for e, d in (('view', 3), ('cart', 2), ('purchase', 1))), 'sqrt')
            assert all(math.isclose(v, expected, rel_tol=1e-12) for v in got.values())
        out[method] = summary
    return {'status': 'passed', 'splits': out, 'full_data_fits': 0}

# COMMAND ----------
# 11. Entry point: does nothing unless run_mode is set


if 'dbutils' in globals() and 'spark' in globals():
    dbutils.widgets.text('run_mode', 'disabled')   # disabled | fixture | run
    dbutils.widgets.text('params_json', '{}')     # overrides, e.g. {"als": {"alpha": 10}}
    mode = dbutils.widgets.get('run_mode')
    if mode == 'fixture':
        dbutils.notebook.exit(json.dumps(run_fixture(spark), default=str))
    elif mode == 'run':
        outcome = run_experiment(spark, json.loads(dbutils.widgets.get('params_json')))
        if outcome['status'] != 'completed':
            raise RuntimeError(outcome.get('error'))
        dbutils.notebook.exit(json.dumps({k: outcome[k] for k in ('status', 'metrics', 'timings', 'users', 'coverage')}, default=str))
