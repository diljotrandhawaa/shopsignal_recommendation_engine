"""Shared logic for the train/evaluate + MLflow pipeline (plain Python module, NOT a notebook).

Everything that decides a NUMBER lives here so it can be unit tested without Spark and hashed
into the `code_sha256` MLflow tag. Sources (copied faithfully, tests compare against them):
  * models/als_random_split_80_20_jan_mar.py  (the notebook that produced our random-split result):
    split_column, strength formula, compression, factor_arrays, masked_topk, user_metrics,
    evaluate_rankings
  * models/parallel_pipeline/als_parallel_lib.py: validate_spec / normalize_spec / spec_json (trial specs)

pyspark is imported lazily inside the Spark helpers, and mlflow only for the pyfunc base class,
so importing this module locally needs numpy only.
"""
import copy
import hashlib
import json
import math
import os
import re

import numpy as np

EVENTS = ('view', 'cart', 'purchase')
OUTCOMES = EVENTS + ('any_interaction',)
METRICS = ('precision', 'recall', 'hit_rate', 'ndcg', 'map', 'mrr')
KS = (5, 10, 20)
TOP_K = 20
USER_BATCH = 256            # reference notebook recommend.user_batch
COMPRESSIONS = ('none', 'sqrt', 'log1p')
SPLIT_MODES = ('random_event', 'random_customer_product_pair')
HASH_BUCKETS = 1000000      # reference split.hash_buckets
ID_RE = re.compile(r'[A-Za-z0-9_.\-]{1,64}')
SPLIT_ID_RE = re.compile(r'[a-z0-9_]{1,40}')

# ------------------------------------------------------------------ trial specs (pluggable weights)
# Copied from als_parallel_lib.validate_spec/normalize_spec; added upper bounds (maxIter <= 100,
# rank <= 500 already, alpha <= 1000, half-life <= 3650 days) so a typo cannot launch a huge job.
ALS_DEFAULTS = {'maxIter': 10, 'regParam': 0.1, 'numUserBlocks': 10, 'numItemBlocks': 10, 'nonnegative': False,
                'checkpointInterval': 10, 'seed': -7777456287253977377, 'coldStartStrategy': 'nan',
                'implicitPrefs': True}
REQUIRED_SPEC = ('trial_id', 'event_weights', 'half_life_days', 'compression', 'alpha', 'rank')
OPTIONAL_SPEC = ('candidate_id', 'label', 'purchase_half_life_exact') + tuple(ALS_DEFAULTS)


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def validate_spec(spec):
    if not isinstance(spec, dict):
        raise ValueError('spec must be an object')
    unknown = set(spec) - set(REQUIRED_SPEC) - set(OPTIONAL_SPEC)
    if unknown:
        raise ValueError('unknown spec keys: %s' % sorted(unknown))
    missing = [k for k in REQUIRED_SPEC if k not in spec]
    if missing:
        raise ValueError('missing spec keys: %s' % missing)
    if not isinstance(spec['trial_id'], str) or not ID_RE.fullmatch(spec['trial_id']):
        raise ValueError('trial_id must match %s' % ID_RE.pattern)
    for key in ('event_weights', 'half_life_days'):
        if not isinstance(spec[key], dict) or set(spec[key]) != set(EVENTS):
            raise ValueError(key + ' needs exactly view/cart/purchase')
        if not all(_num(v) and v > 0 for v in spec[key].values()):
            raise ValueError(key + ' values must be positive finite numbers')
    if not all(v <= 3650 for v in spec['half_life_days'].values()):
        raise ValueError('half_life_days must be <= 3650')
    ex = spec.get('purchase_half_life_exact')
    if ex is not None:
        if not (isinstance(ex, dict) and set(ex) == {'numerator', 'denominator'} and _num(ex['numerator'])
                and _num(ex['denominator']) and ex['numerator'] > 0 and ex['denominator'] > 0):
            raise ValueError('purchase_half_life_exact needs positive numerator/denominator')
    if spec['compression'] not in COMPRESSIONS:
        raise ValueError('compression must be one of %s' % (COMPRESSIONS,))
    if not (_num(spec['alpha']) and 0 < spec['alpha'] <= 1000):
        raise ValueError('alpha must be in (0, 1000]')
    if not (_int(spec['rank']) and 1 <= spec['rank'] <= 500):
        raise ValueError('rank must be an integer 1..500')
    for key in ('maxIter', 'numUserBlocks', 'numItemBlocks', 'checkpointInterval'):
        if key in spec and not (_int(spec[key]) and spec[key] >= 1):
            raise ValueError(key + ' must be a positive integer')
    if 'maxIter' in spec and spec['maxIter'] > 100:
        raise ValueError('maxIter must be <= 100')
    if 'regParam' in spec and not (_num(spec['regParam']) and spec['regParam'] >= 0):
        raise ValueError('regParam must be >= 0')
    if 'seed' in spec and not _int(spec['seed']):
        raise ValueError('seed must be an integer')
    for key in ('nonnegative', 'implicitPrefs'):
        if key in spec and not isinstance(spec[key], bool):
            raise ValueError(key + ' must be boolean')
    if spec.get('implicitPrefs', True) is not True:
        raise ValueError('implicitPrefs must stay True for this protocol')
    if spec.get('coldStartStrategy', 'nan') != 'nan':
        raise ValueError("coldStartStrategy must stay 'nan'")
    for key in ('candidate_id', 'label'):
        if key in spec and not isinstance(spec[key], str):
            raise ValueError(key + ' must be a string')
    return spec


def normalize_spec(spec):
    """Validate and fill ALS defaults so the stored spec is the full effective trial config."""
    out = copy.deepcopy(validate_spec(spec))
    for key, value in ALS_DEFAULTS.items():
        out.setdefault(key, value)
    return validate_spec(out)


def spec_json(spec):
    return json.dumps(normalize_spec(spec), sort_keys=True, separators=(',', ':'), allow_nan=False)


def spec_sha256(spec):
    return hashlib.sha256(spec_json(spec).encode()).hexdigest()


def load_trial_spec(trial_id, trials_dir, trials_file='', inline_json=''):
    """Resolve one trial spec. Priority: inline JSON > combined trials file > trials/<trial_id>.json.
    A combined file is {"trials": [spec, ...]}; trial_ids must be unique inside it."""
    if inline_json.strip():
        spec, source = json.loads(inline_json), 'inline_json'
    elif trials_file.strip():
        path = trials_file if os.path.isabs(trials_file) else os.path.join(os.path.dirname(trials_dir), trials_file)
        with open(path, encoding='utf-8') as fh:
            data = json.load(fh)
        ids = [t.get('trial_id') for t in data['trials']]
        if len(ids) != len(set(ids)):
            raise ValueError('duplicate trial_id in %s' % trials_file)
        found = [t for t in data['trials'] if t.get('trial_id') == trial_id]
        if len(found) != 1:
            raise KeyError('trial_id %r not found in %s' % (trial_id, trials_file))
        spec, source = found[0], trials_file
    else:
        if not ID_RE.fullmatch(trial_id or ''):
            raise ValueError('trial_id must match %s' % ID_RE.pattern)
        path = os.path.join(trials_dir, trial_id + '.json')
        with open(path, encoding='utf-8') as fh:
            spec = json.load(fh)
        source = 'trials/%s.json' % trial_id
    spec = normalize_spec(spec)
    if trial_id and spec['trial_id'] != trial_id:
        raise ValueError('trial_id parameter %r != spec trial_id %r' % (trial_id, spec['trial_id']))
    return spec, source


def flatten_params(spec, prefix=''):
    """Flattened spec for mlflow.log_params: event_weights.view, half_life_days.purchase, alpha, ..."""
    out = {}
    for k, v in sorted(spec.items()):
        key = prefix + k
        if isinstance(v, dict):
            out.update(flatten_params(v, key + '.'))
        else:
            out[key] = v
    return out


def half_lives(spec):
    h = dict(spec['half_life_days'])
    ex = spec.get('purchase_half_life_exact')
    if ex is not None:
        h['purchase'] = ex['numerator'] / ex['denominator']
    return h


def daily_retention(spec):
    """Reference make_config: daily_retention = 2 ** (-1 / half_life_days)."""
    return {e: 2 ** (-1 / v) for e, v in half_lives(spec).items()}


# ------------------------------------------------------------------ strengths (plain-Python twins)
def compress_value(value, method):
    """Plain-Python twin of compress_column (reference notebook)."""
    return {'none': lambda: value, 'sqrt': lambda: math.sqrt(value), 'log1p': lambda: math.log1p(value)}[method]()


def event_contribution_value(event_type, age_days, spec):
    """weight x daily_retention ** age_days (reference event_contribution_value)."""
    return spec['event_weights'][event_type] * daily_retention(spec)[event_type] ** age_days


def pair_strength_value(events, spec):
    """events: [(event_type, age_days), ...] of ONE (user, product) pair -> compressed strength.
    Order: per-event weight x decay -> SUM per pair -> compression (same as the Spark path)."""
    return compress_value(sum(event_contribution_value(e, a, spec) for e, a in events), spec['compression'])


# ------------------------------------------------------------------ Top-K (reference notebook, verbatim logic)
def factor_arrays(factor_rows, rank):
    """Rows of (id, features) -> IDs sorted ascending with a matching float32 matrix."""
    ids = np.asarray([r[0] for r in factor_rows], dtype=np.int64)
    mat = np.asarray([r[1] for r in factor_rows], dtype=np.float32).reshape(len(ids), rank)
    assert len(np.unique(ids)) == len(ids) and np.isfinite(mat).all()
    order = np.argsort(ids)
    return ids[order], np.ascontiguousarray(mat[order])


def masked_topk(user_matrix, item_matrix, item_ids, exclude_indices, k, user_batch=USER_BATCH):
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


def group_sets(users, items):
    """Parallel arrays -> {user: set(items)} (numpy grouping, no Python loop per row)."""
    users = np.asarray(users, dtype=np.int64); items = np.asarray(items, dtype=np.int64)
    if not len(users):
        return {}
    order = np.lexsort((items, users))
    u, it = users[order], items[order]
    starts = np.flatnonzero(np.r_[True, u[1:] != u[:-1]])
    ends = np.r_[starts[1:], len(u)]
    return {int(u[s]): set(it[s:e].tolist()) for s, e in zip(starts, ends)}


def recommend(U, uids, V, vids, users, history_by_user, k=TOP_K, exclude_seen=False, user_batch=USER_BATCH):
    """Reference recommend_for_users without Spark: exact Top-K for `users` (all must have factors).
    exclude_seen=False (reference default) keeps training products eligible, so repeats can be hits."""
    selected = np.array(sorted(users), dtype=np.int64)
    rows = np.searchsorted(uids, selected)
    assert np.array_equal(uids[np.minimum(rows, len(uids) - 1)], selected), 'Some evaluated users have no factors'
    if exclude_seen:
        exclude = [np.searchsorted(vids, np.array(sorted(history_by_user.get(int(u), ())), dtype=np.int64)) for u in selected]
    else:
        exclude = [np.empty(0, np.int64) for _ in selected]
    top_ids, top_scores = masked_topk(U[rows], V, vids, exclude, k, user_batch)
    return selected, top_ids, top_scores


# ------------------------------------------------------------------ metrics (reference notebook, verbatim logic)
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


def build_targets(by_event, users):
    """{outcome: {user: set(products)}} restricted to evaluated users; any_interaction = union
    (reference collect_holdout_targets)."""
    targets = {o: {} for o in OUTCOMES}
    for e in EVENTS:
        for u, items in by_event.get(e, {}).items():
            if u in users and items:
                targets[e][u] = set(items)
                targets['any_interaction'].setdefault(u, set()).update(items)
    return targets


def metric_key(outcome, metric, k):
    """MLflow metric name, e.g. any_interaction.hit_rate.at_20"""
    return '%s.%s.at_%s' % (outcome, metric, k)


def mlflow_metrics(metrics):
    """Flatten evaluate_rankings output -> {name: float} for mlflow.log_metrics (None values skipped)."""
    out = {}
    for outcome, r in metrics.items():
        out['%s.evaluated_users' % outcome] = float(r['evaluated_users'])
        out['%s.target_pairs' % outcome] = float(r['target_pairs'])
        for k, vals in r['at_k'].items():
            for m, v in vals.items():
                if v is not None:
                    out[metric_key(outcome, m, k)] = float(v)
    return out


def code_sha256(paths):
    """sha256 over the given source files (sorted by name) - the MLflow `code_sha256` tag."""
    h = hashlib.sha256()
    for p in sorted(paths, key=os.path.basename):
        h.update(os.path.basename(p).encode() + b'\0')
        with open(p, 'rb') as fh:
            h.update(fh.read())
    return h.hexdigest()


# ------------------------------------------------------------------ Spark helpers (lazy import; Databricks only)
def split_column(split_mode, seed, train_fraction, hash_buckets=HASH_BUCKETS):
    """Reference split_column: True when the row goes to TRAINING.
    bucket = pmod(xxhash64(seed, user_id, product_id[, event_type, event_time]), 1e6) < round(fraction * 1e6).
    xxhash64 is a deterministic function of the column VALUES and TYPES (not of row order, partitioning
    or cluster), so the same table content gives the same split in any workspace."""
    from pyspark.sql import functions as F
    key = [F.col('user_id'), F.col('product_id')]
    if split_mode == 'random_event':
        key += [F.col('event_type'), F.col('event_time')]
    bucket = F.pmod(F.xxhash64(F.lit(seed), *key), F.lit(hash_buckets))
    return bucket < F.lit(int(round(train_fraction * hash_buckets)))


def compress_column(column, method):
    from pyspark.sql import functions as F
    return {'none': lambda: column, 'sqrt': lambda: F.sqrt(column), 'log1p': lambda: F.log1p(column)}[method]()


def build_interaction_strengths(train, spec, recency_reference_utc):
    """Reference build_interaction_strengths: weight x retention**age_days, summed per pair, then compressed."""
    from pyspark.sql import functions as F
    ref = F.lit(recency_reference_utc).cast('timestamp')
    assert not train.where(F.col('event_time') > ref).limit(1).count(), 'Event after the recency reference time'
    weights = F.create_map(*[F.lit(v) for kv in spec['event_weights'].items() for v in kv])
    retention = F.create_map(*[F.lit(v) for kv in daily_retention(spec).items() for v in kv])
    age_days = (F.unix_micros(ref) - F.unix_micros(F.col('event_time'))) / F.lit(86400000000.0)
    contributions = train.withColumn('contribution', weights[F.col('event_type')] * F.pow(retention[F.col('event_type')], age_days))
    pairs = contributions.groupBy('user_id', 'product_id').agg(
        F.sum('contribution').alias('raw_strength'),
        *[F.sum(F.when(F.col('event_type') == e, 1).otherwise(0)).alias(e + '_count') for e in EVENTS])
    return pairs.withColumn('interaction_strength', compress_column(F.col('raw_strength'), spec['compression']))


def als_params(spec):
    keys = ('rank', 'alpha', 'regParam', 'maxIter', 'implicitPrefs', 'nonnegative', 'numUserBlocks',
            'numItemBlocks', 'checkpointInterval', 'coldStartStrategy', 'seed')
    return {k: spec[k] for k in keys}


# ------------------------------------------------------------------ MLflow pyfunc model
try:  # base class only; local tests run without mlflow
    from mlflow.pyfunc import PythonModel as _PythonModel
except Exception:  # noqa: BLE001
    _PythonModel = object


def model_signature(default_exclude_seen=False, k=TOP_K):
    """Explicit pyfunc signature (not inferred: inference needs scipy and guesses types).
    Input: user_id long. Output: user_id long, rank int, product_id long, score float. Params: k, exclude_seen."""
    from mlflow.models.signature import ModelSignature
    from mlflow.types.schema import ColSpec, ParamSchema, ParamSpec, Schema
    return ModelSignature(
        inputs=Schema([ColSpec('long', 'user_id')]),
        outputs=Schema([ColSpec('long', 'user_id'), ColSpec('integer', 'rank'), ColSpec('long', 'product_id'),
                        ColSpec('float', 'score')]),
        params=ParamSchema([ParamSpec('k', 'long', int(k)), ParamSpec('exclude_seen', 'boolean', bool(default_exclude_seen))]))


def save_model_arrays(path, uids, U, vids, V, history_by_user):
    """One .npz with factors + training history (CSR: hist_users/hist_indptr/hist_items)."""
    hu = np.array(sorted(history_by_user), dtype=np.int64)
    lists = [np.array(sorted(history_by_user[int(u)]), dtype=np.int64) for u in hu]
    indptr = np.zeros(len(hu) + 1, dtype=np.int64)
    indptr[1:] = np.cumsum([len(x) for x in lists])
    items = np.concatenate(lists) if lists else np.empty(0, np.int64)
    np.savez_compressed(path, user_ids=uids, user_factors=U, item_ids=vids, item_factors=V,
                        hist_users=hu, hist_indptr=indptr, hist_items=items)
    return path


class ALSTopKModel(_PythonModel):
    """pyfunc: input DataFrame with column `user_id`; output one row per (user_id, rank) with product_id
    and score, using the same exact dot-product Top-K as the evaluation. Params: k (default 20),
    exclude_seen (default = the trial's evaluation policy, False). Unknown users return no rows."""

    def __init__(self, default_exclude_seen=False):
        self.default_exclude_seen = bool(default_exclude_seen)

    def load_context(self, context):
        self._load(context.artifacts['als_arrays'])

    def _load(self, path):
        z = np.load(path)
        self.uids, self.U = z['user_ids'], z['user_factors']
        self.vids, self.V = z['item_ids'], z['item_factors']
        self.hist_users, self.hist_indptr, self.hist_items = z['hist_users'], z['hist_indptr'], z['hist_items']

    def _seen(self, user):
        i = np.searchsorted(self.hist_users, user)
        if i < len(self.hist_users) and self.hist_users[i] == user:
            return self.hist_items[self.hist_indptr[i]:self.hist_indptr[i + 1]]
        return np.empty(0, np.int64)

    def predict(self, context, model_input, params=None):
        import pandas as pd
        params = params or {}
        k = int(params.get('k', TOP_K))
        exclude_seen = bool(params.get('exclude_seen', self.default_exclude_seen))
        frame = model_input if isinstance(model_input, pd.DataFrame) else pd.DataFrame({'user_id': model_input})
        req = np.unique(frame['user_id'].to_numpy(np.int64))
        pos = np.searchsorted(self.uids, req)
        known = req[(pos < len(self.uids)) & (self.uids[np.minimum(pos, len(self.uids) - 1)] == req)]
        if not len(known):
            return pd.DataFrame({'user_id': np.empty(0, np.int64), 'rank': np.empty(0, np.int32),
                                 'product_id': np.empty(0, np.int64), 'score': np.empty(0, np.float32)})
        hist = {int(u): set(self._seen(u).tolist()) for u in known} if exclude_seen else {}
        users, ids, scores = recommend(self.U, self.uids, self.V, self.vids, set(known.tolist()), hist,
                                       k=k, exclude_seen=exclude_seen)
        width = ids.shape[1]
        return pd.DataFrame({'user_id': np.repeat(users, width), 'rank': np.tile(np.arange(1, width + 1, dtype=np.int32), len(users)),
                             'product_id': ids.reshape(-1), 'score': scores.reshape(-1)})
