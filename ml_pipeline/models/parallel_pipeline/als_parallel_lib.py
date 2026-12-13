"""Shared code for the parallel chronological ALS pipeline (Round 1 protocol).

Pure-Python parts (config, Top-K, metrics, long-format flattening) are unit tested
locally against the Round 1 reference code. Spark helpers import pyspark lazily, so
importing this module performs no Spark action.

Numeric/metric functions below keep the exact logic of
models/runs/als_structured_search_18/prediction_notebook_v1.py and
production_metrics_v1.py (the Round 1 reference); tests assert identical outputs.
"""
import copy
import hashlib
import json
import math
import re
import time
from datetime import datetime, timezone

import numpy as np

# ------------------------------------------------------------------ fixed protocol
# Split logic lives ONLY in a 01_prepare notebook. 02/03 read every split-dependent value
# (train events, holdout targets, train history, recency reference, expected counts) from the
# prep tables of the requested split_id, so another prepare variant plugs in unchanged.
SCHEMA = 'customer_behavior_data.gold'
SOURCE_TABLE = 'customer_behavior_data.gold.events_jan_mar_recurring_buyers'
SOURCE_VERSION = 1
OBSERVATION_START_UTC = '2020-01-01T00:00:00Z'
OBSERVATION_END_EXCLUSIVE_UTC = '2020-04-01T00:00:00Z'
CHRONO_SPLIT_ID = 'chrono_20200308'
CHRONO_CUTOFF_UTC = '2020-03-08T09:02:43Z'   # Round 1 cutoff and recency reference
CHRONO_EXPECTED = {'total_events': 7734928, 'users': 39898, 'train_events': 6187944, 'holdout_events': 1546984,
                   'train_pairs': 2290624, 'train_users': 39898, 'train_items': 175403,
                   'holdout_active_users': 34848, 'purchase_positive_users': 29945,
                   'known_purchase_positive_users': 29715}
PREP_KINDS = ('train_events', 'holdout_targets', 'train_history', 'split_metadata')
PREP_LAYOUT_VERSION = 'v1'
TOP_K = 20
USER_CHUNK = 5120
USER_BATCH = 128
ITEM_BATCH = 32768
SPLIT_ID_RE = re.compile(r'[a-z0-9_]{1,40}')


def prep_table_names(split_id):
    if not isinstance(split_id, str) or not SPLIT_ID_RE.fullmatch(split_id):
        raise ValueError('split_id must match %s' % SPLIT_ID_RE.pattern)
    return {k: f'{SCHEMA}.als_{split_id}_{PREP_LAYOUT_VERSION}_{k}' for k in PREP_KINDS}


CONFIGS_TABLE = f'{SCHEMA}.als_trial_configs'
CONFIGS_SCHEMA = ('round STRING, trial_id STRING, run_order INT, candidate_id STRING, view_weight DOUBLE, cart_weight DOUBLE, '
                  'purchase_weight DOUBLE, view_half_life_days DOUBLE, cart_half_life_days DOUBLE, '
                  'purchase_half_life_days DOUBLE, compression STRING, alpha DOUBLE, rank INT, reg_param DOUBLE, '
                  'max_iter INT, seed BIGINT, config_json STRING, config_sha256 STRING, registered_at TIMESTAMP')


def config_row(round_label, spec, run_order):
    """One als_trial_configs row (readable columns + the exact normalized config_json the trial uses)."""
    s = normalize_spec(spec); text = spec_json(s)
    if not ID_RE.fullmatch(round_label):
        raise ValueError('round label must match %s' % ID_RE.pattern)
    w, h = s['event_weights'], s['half_life_days']
    return {'round': round_label, 'trial_id': s['trial_id'], 'run_order': int(run_order), 'candidate_id': s.get('candidate_id'),
            'view_weight': float(w['view']), 'cart_weight': float(w['cart']), 'purchase_weight': float(w['purchase']),
            'view_half_life_days': float(h['view']), 'cart_half_life_days': float(h['cart']),
            'purchase_half_life_days': float(h['purchase']), 'compression': s['compression'], 'alpha': float(s['alpha']),
            'rank': int(s['rank']), 'reg_param': float(s['regParam']), 'max_iter': int(s['maxIter']), 'seed': int(s['seed']),
            'config_json': text, 'config_sha256': hashlib.sha256(text.encode()).hexdigest()}


def shared_table_names():
    return {'recommendations': f'{SCHEMA}.als_trial_recommendations',
            'train_runs': f'{SCHEMA}.als_trial_train_runs',
            'results': f'{SCHEMA}.als_trial_results',
            'results_summary': f'{SCHEMA}.als_trial_results_summary'}


SPLIT_METADATA_SCHEMA = ('split_id STRING, split_method STRING, split_parameters_json STRING, source_table STRING, '
                         'source_delta_version INT, observation_start_utc STRING, observation_end_exclusive_utc STRING, '
                         'recency_reference_utc STRING, expected_counts_json STRING, prep_layout_version STRING')


def chrono_split_metadata():
    """Identity of the Round 1 chronological split; prepare skips only when this matches exactly."""
    return {'split_id': CHRONO_SPLIT_ID, 'split_method': 'chronological_event_cutoff',
            'split_parameters_json': json.dumps({'train_end_exclusive_utc': CHRONO_CUTOFF_UTC,
                                                 'holdout_end_exclusive_utc': OBSERVATION_END_EXCLUSIVE_UTC}, sort_keys=True),
            'source_table': SOURCE_TABLE, 'source_delta_version': SOURCE_VERSION,
            'observation_start_utc': OBSERVATION_START_UTC, 'observation_end_exclusive_utc': OBSERVATION_END_EXCLUSIVE_UTC,
            'recency_reference_utc': CHRONO_CUTOFF_UTC,
            'expected_counts_json': json.dumps(CHRONO_EXPECTED, sort_keys=True), 'prep_layout_version': PREP_LAYOUT_VERSION}


# ------------------------------------------------------------------ trial specs
EVENTS = ('view', 'cart', 'purchase')
ALS_DEFAULTS = {'maxIter': 10, 'regParam': 0.1, 'numUserBlocks': 10, 'numItemBlocks': 10, 'nonnegative': False,
                'checkpointInterval': 10, 'seed': -7777456287253977377, 'coldStartStrategy': 'nan',
                'implicitPrefs': True}
REQUIRED_SPEC = ('trial_id', 'event_weights', 'half_life_days', 'compression', 'alpha', 'rank')
OPTIONAL_SPEC = ('candidate_id', 'label', 'purchase_half_life_exact') + tuple(ALS_DEFAULTS)
COMPRESSIONS = ('none', 'sqrt', 'log1p')
ID_RE = re.compile(r'[A-Za-z0-9_.\-]{1,64}')


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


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
    ex = spec.get('purchase_half_life_exact')
    if ex is not None:
        if not (isinstance(ex, dict) and {'numerator', 'denominator'} <= set(ex) and _num(ex['numerator'])
                and _num(ex['denominator']) and ex['numerator'] > 0 and ex['denominator'] > 0):
            raise ValueError('purchase_half_life_exact needs positive numerator/denominator')
    if spec['compression'] not in COMPRESSIONS:
        raise ValueError('compression must be one of %s' % (COMPRESSIONS,))
    if not (_num(spec['alpha']) and spec['alpha'] > 0):
        raise ValueError('alpha must be positive')
    if not (isinstance(spec['rank'], int) and not isinstance(spec['rank'], bool) and 1 <= spec['rank'] <= 500):
        raise ValueError('rank must be an integer 1..500')
    for key in ('maxIter', 'numUserBlocks', 'numItemBlocks', 'checkpointInterval'):
        if key in spec and not (isinstance(spec[key], int) and not isinstance(spec[key], bool) and spec[key] >= 1):
            raise ValueError(key + ' must be a positive integer')
    if 'regParam' in spec and not (_num(spec['regParam']) and spec['regParam'] >= 0):
        raise ValueError('regParam must be >= 0')
    if 'seed' in spec and not (isinstance(spec['seed'], int) and not isinstance(spec['seed'], bool)):
        raise ValueError('seed must be an integer')
    for key in ('nonnegative', 'implicitPrefs'):
        if key in spec and not isinstance(spec[key], bool):
            raise ValueError(key + ' must be boolean')
    if spec.get('implicitPrefs', True) is not True:
        raise ValueError('implicitPrefs must stay True for this protocol')
    if spec.get('coldStartStrategy', 'nan') != 'nan':
        raise ValueError("coldStartStrategy must stay 'nan'")
    return spec


def normalize_spec(spec):
    """Validate and fill ALS defaults so the stored spec is the full effective trial config."""
    out = copy.deepcopy(validate_spec(spec))
    for key, value in ALS_DEFAULTS.items():
        out.setdefault(key, value)
    return validate_spec(out)


def parse_spec(text):
    return normalize_spec(json.loads(text))


def spec_json(spec):
    return json.dumps(normalize_spec(spec), sort_keys=True, separators=(',', ':'), allow_nan=False)


def spec_from_round1_trial(trial):
    keep = ('trial_id', 'candidate_id', 'event_weights', 'half_life_days', 'purchase_half_life_exact',
            'compression', 'alpha', 'rank')
    spec = {k: copy.deepcopy(trial[k]) for k in keep if k in trial}
    spec.update(regParam=0.1, maxIter=10, nonnegative=False, implicitPrefs=True, seed=-7777456287253977377)
    return normalize_spec(spec)


def spec_from_round2_candidate(candidate, fixed):
    """Convert a saved Round 2 candidate (evaluation_round_2.json); conversion only, never executes."""
    comp = {'sqrt_after_sum': 'sqrt', 'sqrt': 'sqrt', 'none': 'none', 'log1p': 'log1p'}[candidate['compression']]
    spec = {'trial_id': candidate['candidate_id'], 'candidate_id': candidate['candidate_id'],
            'event_weights': dict(candidate['event_weights']), 'half_life_days': dict(candidate['half_life_days']),
            'compression': comp, 'alpha': candidate['alpha'], 'rank': candidate['rank'],
            'regParam': fixed['regParam'], 'maxIter': fixed['maxIter'], 'nonnegative': fixed['nonnegative'],
            'implicitPrefs': fixed['implicitPrefs'], 'seed': fixed['seed']}
    return normalize_spec(spec)


def build_config(spec, *, recency_reference_utc):
    """Effective config with the same field layout Round 1's trial_config() produced."""
    s = normalize_spec(spec)
    h = copy.deepcopy(s['half_life_days'])
    ex = s.get('purchase_half_life_exact')
    if ex is not None:
        h['purchase'] = ex['numerator'] / ex['denominator']
    params = {'rank': s['rank'], 'maxIter': s['maxIter'], 'regParam': s['regParam'], 'alpha': s['alpha'],
              'numUserBlocks': s['numUserBlocks'], 'numItemBlocks': s['numItemBlocks'],
              'nonnegative': s['nonnegative'], 'checkpointInterval': s['checkpointInterval'], 'seed': s['seed'],
              'coldStartStrategy': s['coldStartStrategy'], 'implicitPrefs': s['implicitPrefs']}
    if not isinstance(recency_reference_utc, str) or not recency_reference_utc.endswith('Z'):
        raise ValueError('recency_reference_utc must be an explicit UTC ISO string from split metadata')
    return {'experiment_id': s['trial_id'],
            'data': {'source_table': SOURCE_TABLE, 'source_delta_version': SOURCE_VERSION,
                     'observation_start_utc': OBSERVATION_START_UTC,
                     'observation_end_exclusive_utc': OBSERVATION_END_EXCLUSIVE_UTC},
            'split': {'recency_reference_utc': recency_reference_utc},
            'preprocessing': {'event_type_weights': copy.deepcopy(s['event_weights']),
                              'recency': {'method': 'exponential_per_event', 'age_unit': 'elapsed_days',
                                          'half_life_days': h,
                                          'daily_retention_factor': {e: 2 ** (-1 / v) for e, v in h.items()},
                                          'reference_time_utc': recency_reference_utc,
                                          'formula': 'event_weight * daily_retention_factor ** event_age_days'},
                              'compression': {'method': s['compression'],
                                              'applied_to': 'sum_of_weighted_decayed_events_per_customer_product_pair'},
                              'operation_order': ['split_events_under_agreed_protocol', 'apply_per_event_weight_and_decay',
                                                  'sum_per_customer_product_pair', s['compression']]},
            'als': {'parameters': params},
            'evaluation': {'k': [5, 10, 20], 'top_k': TOP_K, 'seen_item_policy': 'allow_seen',
                           'candidate_universe': 'all_fitted_training_items',
                           'tie_break': 'score descending then original product_id ascending'},
            'spec': s}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def utc():
    return datetime.now(timezone.utc).isoformat()


# ------------------------------------------------------------------ Top-K (verbatim logic from Round 1)
def _select(scores, ids, k, memory):
    """Unordered exact best K, resolving kth-score ties by smallest IDs."""
    k = min(k, len(ids))
    if k == 0: return ids[:0], scores[:0]
    if k == len(ids): return ids, scores
    partition = np.partition(scores, len(scores) - k)
    threshold = partition[len(scores) - k]
    above = np.flatnonzero(scores > threshold)
    tied = np.flatnonzero(scores == threshold)
    need = k - len(above)
    tie_ids = ids[tied]
    tie_partition = np.argpartition(tie_ids, need - 1)[:need]
    chosen = np.concatenate((above, tied[tie_partition]))
    memory['selection_arrays_bytes_max'] = max(memory['selection_arrays_bytes_max'], int(partition.nbytes + above.nbytes + tied.nbytes + tie_ids.nbytes + len(tie_ids) * np.dtype(np.intp).itemsize + chosen.nbytes))
    return ids[chosen], scores[chosen]


def factor_matrix(rows, rank, expected_ids):
    """Validate every collected row then construct sorted original-ID float32 matrix."""
    original = []; values = []
    for identifier, features in rows:
        if not isinstance(identifier, (int, np.integer)) or isinstance(identifier, bool):
            raise ValueError('Factor ID must be integer')
        if len(features) != rank: raise ValueError('Factor rank mismatch')
        original.append(identifier); values.append(features)
    ids = np.asarray(original, dtype=np.int64)
    expected = np.asarray(expected_ids, dtype=np.int64)
    if len(np.unique(ids)) != len(ids) or not np.array_equal(np.sort(ids), np.sort(expected)):
        raise ValueError('Duplicate, missing or extra factor IDs')
    matrix = np.asarray(values, dtype=np.float32).reshape(len(ids), rank)
    if not np.isfinite(matrix).all(): raise ValueError('Nonfinite factors')
    order = np.argsort(ids)
    return np.ascontiguousarray(ids[order]), np.ascontiguousarray(matrix[order])


def batched_topk(user_matrix, item_matrix, item_ids, k=20, user_batch=128, item_batch=16384):
    """Return (IDs, scores, instrumentation), retaining no all-user score matrix."""
    u = np.asarray(user_matrix); v = np.asarray(item_matrix); ids = np.asarray(item_ids)
    if any(not isinstance(x, (int, np.integer)) or isinstance(x, bool) or x <= 0 for x in (k, user_batch, item_batch)):
        raise ValueError('k and batch sizes must be positive integers')
    if u.ndim != 2 or v.ndim != 2 or u.shape[1] != v.shape[1] or u.shape[1] == 0:
        raise ValueError('Factor matrices require matching positive rank')
    if u.dtype != np.float32 or v.dtype != np.float32:
        raise ValueError('Factors must be float32 without implicit precision conversion')
    if ids.ndim != 1 or ids.dtype != np.int64 or len(ids) != len(v) or len(np.unique(ids)) != len(ids):
        raise ValueError('Item IDs must be unique INT64 and cover every factor row')
    if not np.isfinite(u).all() or not np.isfinite(v).all():
        raise ValueError('Nonfinite factor')
    n = len(u); m = len(v); width = min(k, m)
    out_ids = np.empty((n, width), np.int64); out_scores = np.empty((n, width), np.float32)
    stats = {'score_count': 0, 'matmul_seconds': 0., 'selection_merge_seconds': 0., 'final_sort_output_seconds': 0., 'score_tile_bytes_max': 0, 'selection_arrays_bytes_max': 0}
    started = time.perf_counter()
    for a in range(0, n, user_batch):
        rows = min(user_batch, n - a)
        best = [(np.empty(0, np.int64), np.empty(0, np.float32)) for _ in range(rows)]
        for b in range(0, m, item_batch):
            t = time.perf_counter(); tile = u[a:a + rows] @ v[b:b + item_batch].T
            stats['matmul_seconds'] += time.perf_counter() - t
            if not np.isfinite(tile).all(): raise ValueError('Nonfinite computed score; refusing silent candidate loss')
            stats['score_tile_bytes_max'] = max(stats['score_tile_bytes_max'], int(tile.nbytes))
            stats['score_count'] += tile.size
            t = time.perf_counter()
            for row in range(rows):
                ci, cs = _select(tile[row], ids[b:b + item_batch], width, stats)
                bi, bs = best[row]
                best[row] = _select(np.concatenate((bs, cs)), np.concatenate((bi, ci)), width, stats)
            stats['selection_merge_seconds'] += time.perf_counter() - t
            del tile
        t = time.perf_counter()
        for row, (bi, bs) in enumerate(best):
            order = np.lexsort((bi, -bs)); out_ids[a + row] = bi[order]; out_scores[a + row] = bs[order]
        stats['final_sort_output_seconds'] += time.perf_counter() - t
    stats['total_seconds'] = time.perf_counter() - started
    stats['throughput_scores_per_second'] = stats['score_count'] / stats['total_seconds'] if stats['total_seconds'] else None
    return out_ids, out_scores, stats


def topk_all_users(U, uids, V, vids, active_ids):
    """Round 1 chunking: 5120-user chunks, user_batch 128, item_batch 32768, Top20."""
    selected = np.array(sorted(active_ids), dtype=np.int64)
    indices = np.searchsorted(uids, selected)
    if not np.array_equal(uids[indices], selected):
        raise ValueError('active user without factors')
    topids = np.empty((len(selected), TOP_K), dtype=np.int64); scores = np.empty((len(selected), TOP_K), dtype=np.float32)
    agg = {'score_count': 0, 'matmul_seconds': 0., 'selection_merge_seconds': 0., 'final_sort_output_seconds': 0., 'total_seconds': 0.}
    for a in range(0, len(selected), USER_CHUNK):
        b = min(a + USER_CHUNK, len(selected))
        ni, ns, stats = batched_topk(U[indices[a:b]], V, vids, k=TOP_K, user_batch=USER_BATCH, item_batch=ITEM_BATCH)
        if ni.shape != (b - a, TOP_K) or not np.isfinite(ns).all() or stats['score_count'] != (b - a) * len(V):
            raise ValueError('Top-K chunk incomplete')
        topids[a:b] = ni; scores[a:b] = ns
        for key in agg:
            agg[key] += stats[key]
    for i in range(len(selected)):
        ids = topids[i].tolist(); sc = scores[i].tolist()
        if len(set(ids)) != TOP_K or list(zip(sc, ids)) != sorted(zip(sc, ids), key=lambda p: (-p[0], p[1])):
            raise ValueError('Top-K ordering/uniqueness violated')
    return selected, topids, scores, agg


# ------------------------------------------------------------------ metrics (verbatim logic from production_metrics_v1)
EVALUATION_GAINS = {'view': 1, 'cart': 7, 'purchase': 10}
GROUPS = ('previously_purchased', 'previously_interacted_never_purchased', 'new_to_customer_known_catalog', 'unknown_catalog')
METRICS = ('precision', 'recall', 'hit_rate', 'ndcg', 'map', 'mrr')
KS = (5, 10, 20)


def user_metrics(recommendations, targets, k):
    """Binary relevance, fixed-k precision, AP denominator min(k, |targets|)."""
    if len(recommendations) != len(set(recommendations)):
        raise ValueError('Duplicate recommendation IDs')
    targets = set(targets)
    if not targets:
        raise ValueError('No positives: undefined macro denominator')
    hits = 0; ap = 0.0; dcg = 0.0; rr = 0.0
    for rank, item in enumerate(recommendations[:k], 1):
        if item in targets:
            hits += 1; ap += hits / rank; dcg += 1 / math.log2(rank + 1)
            if rr == 0: rr = 1 / rank
    ideal = sum(1 / math.log2(i + 1) for i in range(1, min(k, len(targets)) + 1))
    return dict(precision=hits / k, recall=hits / len(targets), ndcg=dcg / ideal,
                map=ap / min(k, len(targets)), hit_rate=float(hits > 0), mrr=rr)


def summarize_rankings(recs, targets, ks):
    if not targets:
        raise ValueError('No purchase-positive users')
    for uid in targets:
        if uid not in recs or len(recs[uid]) < max(ks):
            raise ValueError('Missing or underfilled recommendation list')
    result = {}
    for k in ks:
        totals = {key: 0.0 for key in ('precision', 'recall', 'ndcg', 'map', 'hit_rate', 'mrr')}
        for uid, relevant in targets.items():
            for key, value in user_metrics(recs.get(uid, []), relevant, k).items():
                totals[key] += value
        result[str(k)] = {key: value / len(targets) for key, value in totals.items()}
        result[str(k)]['evaluated_users'] = len(targets)
    return result


def build_outcomes(full):
    full = {event: full[event] for event in EVENTS}
    grades = {}
    for event in EVENTS:
        for u, items in full[event].items():
            user_grades = grades.setdefault(u, {})
            for item in items:
                user_grades[item] = max(user_grades.get(item, 0), EVALUATION_GAINS[event])
    full['any_interaction'] = {u: set(items) for u, items in grades.items()}
    return full, grades


def known_outcomes(full, train_items):
    return {event: {u: hits for u, items in targets.items() if (hits := items & train_items)}
            for event, targets in full.items()}


def graded_ndcg(recs, gains, k):
    dcg = sum(gains.get(item, 0) / math.log2(rank + 1) for rank, item in enumerate(recs[:k], 1))
    ideal = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(sorted(gains.values(), reverse=True)[:k], 1))
    return dcg / ideal


def binary_panels(recs, full, known, ks):
    result = {event: {panel: summarize_rankings(recs, targets, ks) if targets else None
                      for panel, targets in [('full_targets', full[event]), ('known_targets', known[event])]}
              for event in full}
    purchases = result['purchase']['full_targets']
    result['purchase_fixed'] = {str(k): dict(evaluated_users=len(recs),
        **{m: purchases[str(k)][m] * len(full['purchase']) / len(recs) if purchases else 0.0
           for m in ('precision', 'hit_rate', 'mrr')}) for k in ks}
    return result


def outcome_fixture():
    full, grades = build_outcomes({'view': {1: {11, 12}}, 'cart': {1: {12}}, 'purchase': {1: {12, 13}, 2: {14}}})
    assert grades == {1: {11: 1, 12: 10, 13: 10}, 2: {14: 10}}
    assert full['view'][1] & full['cart'][1] & full['purchase'][1] == {12}
    assert full['any_interaction'][1] == {11, 12, 13}
    known = known_outcomes(full, {11, 12})
    assert known['purchase'] == {1: {12}}
    assert known_outcomes(full, {99})['purchase'] == {}
    assert graded_ndcg([12, 13], grades[1], 2) == 1
    assert math.isclose(graded_ndcg([11, 12], grades[1], 1), .1)
    assert graded_ndcg([99], grades[1], 1) == 0
    assert graded_ndcg([11, 99], {11: 1, 12: 1}, 2) == user_metrics([11, 99], {11, 12}, 2)['ndcg']


def history_group(item, h, catalog):
    if item not in catalog: return 'unknown_catalog'
    if item in h['purchased']: return 'previously_purchased'
    if item in h['seen']: return 'previously_interacted_never_purchased'
    return 'new_to_customer_known_catalog'


def binary_cell(recs, targets, k):
    targets = set(targets); hits = 0; ap = 0.; dcg = 0.; rr = 0.
    for rank, item in enumerate(recs[:k], 1):
        if item in targets:
            hits += 1; ap += hits / rank; dcg += 1 / math.log2(rank + 1)
            if not rr: rr = 1 / rank
    ideal = math.fsum(1 / math.log2(r + 1) for r in range(1, min(k, len(targets)) + 1))
    return dict(precision=hits / k, recall=hits / len(targets) if targets else None,
                hit_rate=float(hits > 0), ndcg=dcg / ideal if ideal else None,
                map=ap / min(k, len(targets)) if targets else None, mrr=rr)


def evaluate_extended(recs, by_event, history, catalog):
    full = {e: {u: set(t) for u, t in by_event[e].items()} for e in EVENTS}
    grades = {u: {} for u in recs}
    for e, g in zip(EVENTS, (1, 7, 10)):
        for u, ts in full[e].items():
            for p in ts: grades[u][p] = max(grades[u].get(p, 0), g)
    full['any_interaction'] = {u: set(g) for u, g in grades.items()}
    users = set(recs); purchasers = {u for u, ts in full['purchase'].items() if ts}
    repeats = {u for u in purchasers if full['purchase'][u] & history[u]['purchased']}
    segments = {'all': sorted(users), 'nonpurchasers': sorted(users - purchasers), 'purchasers': sorted(purchasers), 'repeat_purchasers': sorted(repeats)}
    assert set(segments['nonpurchasers']).isdisjoint(purchasers)
    assert set(segments['nonpurchasers']) | purchasers == users
    assert repeats <= purchasers
    panels = {}; graded = {}; mix = {}; group_counts = {}
    for action, targets in full.items():
        classified = {u: {p: history_group(p, history[u], catalog) for p in targets.get(u, ())} for u in users}
        partitions = {g: {u: {p for p, v in classified[u].items() if v == g} for u in users} for g in GROUPS}
        for u in users:
            assert sum(len(partitions[g][u]) for g in GROUPS) == len(targets.get(u, ()))
        variants = {'all': {u: targets.get(u, set()) for u in users}, 'known_catalog': {u: targets.get(u, set()) & catalog for u in users}, **partitions}
        for group, tsets in variants.items():
            cells = {u: {str(k): binary_cell(recs[u], tsets[u], k) for k in KS} for u in users}
            for segment, ids in segments.items():
                positive = [u for u in ids if tsets[u]]
                group_counts[segment + '/' + action + '/' + group] = {'target_pairs': sum(len(tsets[u]) for u in ids), 'positive_users': len(positive), 'no_target_users': len(ids) - len(positive)}
                for policy, pop in [('fixed', ids), ('positive', positive)]:
                    denom = {m: len(positive) if m in ('recall', 'map', 'ndcg') else len(pop) for m in METRICS}
                    at_k = {str(k): {m: math.fsum(cells[u][str(k)][m] for u in pop if cells[u][str(k)][m] is not None) / denom[m] if denom[m] else None for m in METRICS} for k in KS}
                    panels['/'.join((segment, action, group, policy))] = {'population_users': len(ids), 'evaluated_users': len(pop), 'positive_users': len(positive), 'no_target_users': len(ids) - len(positive), 'target_pairs': sum(len(tsets[u]) for u in ids), 'metric_denominators': denom, 'at_k': at_k}
    for segment, ids in segments.items():
        for group in ('all', 'known_catalog', *GROUPS):
            vals = {str(k): [] for k in KS}; pairs = 0; positive = 0
            for u in ids:
                gs = {p: g for p, g in grades[u].items() if group == 'all' or (group == 'known_catalog' and p in catalog) or history_group(p, history[u], catalog) == group}
                pairs += len(gs)
                if not gs: continue
                positive += 1
                for k in KS:
                    ideal = math.fsum(g / math.log2(r + 1) for r, g in enumerate(sorted(gs.values(), reverse=True)[:k], 1))
                    score = math.fsum(gs.get(p, 0) / math.log2(r + 1) for r, p in enumerate(recs[u][:k], 1))
                    vals[str(k)].append(score / ideal)
            graded[segment + '/' + group] = {'population_users': len(ids), 'positive_users': positive, 'no_target_users': len(ids) - positive, 'target_pairs': pairs, 'at_k': {k: math.fsum(v) / len(v) if v else None for k, v in vals.items()}}
        mix[segment] = {}
        for k in KS:
            counts = {g: 0 for g in GROUPS}; unique = set()
            for u in ids:
                for p in recs[u][:k]: counts[history_group(p, history[u], catalog)] += 1; unique.add(p)
            mix[segment][str(k)] = {'recommendations': len(ids) * k, 'groups': counts, 'unique_recommended_items': len(unique), 'catalog_fraction': len(unique) / len(catalog) if catalog else None}
    return {'segments': segments, 'segment_counts': {s: len(ids) for s, ids in segments.items()}, 'segment_overlap': {'repeat_is_subset_of_purchasers': True, 'repeat_with_mixed_purchase_target_groups': sum(len({history_group(p, history[u], catalog) for p in full['purchase'][u]}) > 1 for u in repeats)}, 'panels': panels, 'graded_ndcg': graded, 'recommendation_mix': mix, 'target_coverage': group_counts, 'primary_display_panel': 'all/any_interaction/all/fixed', 'selection_metric': None, 'winner': None}


def compute_metrics(recs, by_event, history, catalog):
    """Same sequence as Round 1's pipeline_runtime.calculate_local (local evaluator)."""
    full, grades = build_outcomes(by_event)
    known = known_outcomes(full, catalog)
    metrics = binary_panels(recs, full, known, KS)
    metrics['graded_any_interaction'] = {str(k): {'evaluated_users': len(recs), 'ndcg': math.fsum(
        graded_ndcg(recs[u], grades[u], k) for u in set(full['any_interaction'])) / len(recs)} for k in KS}
    return metrics, evaluate_extended(recs, by_event, history, catalog)


# ------------------------------------------------------------------ fast loaders (Arrow/numpy, no Row collects)
def group_sets(users, items):
    """int64 user/item arrays -> {user: set(items)} with Python ints; users in ascending order."""
    users = np.asarray(users, dtype=np.int64); items = np.asarray(items, dtype=np.int64)
    if len(users) == 0:
        return {}
    order = np.lexsort((items, users)); users = users[order]; items = items[order]
    keys, starts = np.unique(users, return_index=True)
    return {int(u): set(chunk.tolist()) for u, chunk in zip(keys, np.split(items, starts[1:]))}


def recs_from_arrays(users, ranks, items, k=TOP_K):
    """Rows (user, rank, product) in any order -> {user: [product at rank 1..k]}; validates layout."""
    users = np.asarray(users, dtype=np.int64); ranks = np.asarray(ranks, dtype=np.int64); items = np.asarray(items, dtype=np.int64)
    if len(users) % k:
        raise ValueError('row count not a multiple of k')
    order = np.lexsort((ranks, users)); users = users[order]; ranks = ranks[order]; items = items[order]
    n = len(users) // k
    um = users.reshape(n, k)
    if not (um == um[:, :1]).all() or len(np.unique(um[:, 0])) != n:
        raise ValueError('each user needs exactly k rows')
    if not (ranks.reshape(n, k) == np.arange(1, k + 1)).all():
        raise ValueError('ranks must be exactly 1..k per user')
    return {int(u): row.tolist() for u, row in zip(um[:, 0], items.reshape(n, k))}


# ------------------------------------------------------------------ long format
LONG_COLUMNS = ('metric_family', 'panel', 'outcome', 'k', 'metric', 'value', 'evaluated_users')


def _row(family, panel, outcome, k, metric, value, users):
    return {'metric_family': family, 'panel': panel, 'outcome': outcome, 'k': None if k is None else int(k),
            'metric': metric, 'value': None if value is None else float(value),
            'evaluated_users': None if users is None else int(users)}


def flatten_results(metrics, ext):
    rows = []
    for outcome in ('view', 'cart', 'purchase', 'any_interaction'):
        for panel in ('full_targets', 'known_targets'):
            block = metrics[outcome][panel]
            for k in KS:
                cell = block[str(k)] if block else None
                for m in METRICS:
                    rows.append(_row('binary', panel, outcome, k, m, cell[m] if cell else None, cell['evaluated_users'] if cell else 0))
    for k in KS:
        cell = metrics['purchase_fixed'][str(k)]
        for m in ('precision', 'hit_rate', 'mrr'):
            rows.append(_row('purchase_fixed', 'all_holdout_active_users', 'purchase', k, m, cell[m], cell['evaluated_users']))
        cell = metrics['graded_any_interaction'][str(k)]
        rows.append(_row('graded_any_interaction', 'all_holdout_active_users', 'any_interaction', k, 'ndcg', cell['ndcg'], cell['evaluated_users']))
    for key, panel in ext['panels'].items():
        outcome = key.split('/')[1]
        for k in KS:
            for m in METRICS:
                rows.append(_row('extended', key, outcome, k, m, panel['at_k'][str(k)][m], panel['metric_denominators'][m]))
    for key, panel in ext['graded_ndcg'].items():
        for k in KS:
            rows.append(_row('extended_graded', key, 'any_interaction', k, 'ndcg', panel['at_k'][str(k)], panel['positive_users']))
    for segment, by_k in ext['recommendation_mix'].items():
        users = ext['segment_counts'][segment]
        for k in KS:
            cell = by_k[str(k)]
            for m in ('recommendations', 'unique_recommended_items', 'catalog_fraction'):
                rows.append(_row('recommendation_mix', segment, None, k, m, cell[m], users))
            for g, n in cell['groups'].items():
                rows.append(_row('recommendation_mix', segment, None, k, 'group_count:' + g, n, users))
    for key, cell in ext['target_coverage'].items():
        for m in ('target_pairs', 'positive_users', 'no_target_users'):
            rows.append(_row('target_coverage', key, key.split('/')[1], None, m, cell[m], None))
    for segment, n in ext['segment_counts'].items():
        rows.append(_row('segment', segment, None, None, 'users', n, n))
    rows.append(_row('segment', 'repeat_purchasers', None, None, 'repeat_with_mixed_purchase_target_groups',
                     ext['segment_overlap']['repeat_with_mixed_purchase_target_groups'], None))
    return rows


def row_key(r):
    return (r['metric_family'], r['panel'], r['outcome'], r['k'], r['metric'])


def index_rows(rows):
    out = {}
    for r in rows:
        key = row_key(r)
        if key in out:
            raise ValueError('duplicate metric key %r' % (key,))
        out[key] = r['value']
    return out


def compare_rows(expected_rows, actual_rows, tolerance=1e-9):
    a = index_rows(expected_rows); b = index_rows(actual_rows)
    missing = sorted(map(str, set(a) ^ set(b)))
    null_mismatch = []; worst = (0.0, None); over = 0; compared = 0
    for key in set(a) & set(b):
        x, y = a[key], b[key]
        if (x is None) != (y is None):
            null_mismatch.append(str(key)); continue
        if x is None:
            continue
        compared += 1
        d = abs(x - y)
        if d > tolerance: over += 1
        if d > worst[0]: worst = (d, key)
    return {'compared_values': compared, 'max_abs_difference': worst[0], 'worst_key': None if worst[1] is None else str(worst[1]),
            'count_over_1e-9': over, 'missing': missing, 'null_mismatch': sorted(null_mismatch)}


def summary_metrics(metrics, ext):
    """Small wide headline set (all at K=20) for the summary table."""
    out = {}
    for outcome in ('any_interaction', 'purchase', 'cart', 'view'):
        cell = metrics[outcome]['full_targets']['20']
        for m in METRICS:
            out[f'{outcome}_{m}_at_20'] = cell[m]
    out['graded_any_interaction_ndcg_at_20'] = metrics['graded_any_interaction']['20']['ndcg']
    fixed = ext['panels']['all/any_interaction/all/fixed']['at_k']['20']
    out['union_fixed_ndcg_at_20'] = fixed['ndcg']
    out['union_fixed_hit_rate_at_20'] = fixed['hit_rate']
    out['catalog_fraction_at_20'] = ext['recommendation_mix']['all']['20']['catalog_fraction']
    return out


def metrics_json(metrics, ext):
    """Full metric JSON without the large per-user segment ID lists."""
    slim = {k: v for k, v in ext.items() if k != 'segments'}
    return json.dumps({'metrics': metrics, 'extended_evaluation': slim}, sort_keys=True, separators=(',', ':'), allow_nan=False)


# ------------------------------------------------------------------ Spark helpers (lazy pyspark import; remote only)
def prepare_strengths(train, c):
    from pyspark.sql import functions as F
    cutoff = F.lit(c['split']['recency_reference_utc']).cast('timestamp')
    if train.where(F.col('event_time') >= cutoff).limit(1).count():
        raise ValueError('Training event at/after recency reference; no clipping/future features')
    weights = F.create_map(*[F.lit(v) for pair in c['preprocessing']['event_type_weights'].items() for v in pair])
    factors = F.create_map(*[F.lit(v) for pair in c['preprocessing']['recency']['daily_retention_factor'].items() for v in pair])
    ages = (F.unix_micros(cutoff) - F.unix_micros(F.col('event_time'))) / F.lit(86400000000.0)
    contributions = train.withColumn('contribution', weights[F.col('event_type')] * F.pow(factors[F.col('event_type')], ages))
    return contributions.groupBy('user_id', 'product_id').agg(
        F.sum('contribution').alias('raw_strength'),
        *[F.sum(F.when(F.col('event_type') == t, 1).otherwise(0)).alias(t + '_count') for t in ('view', 'cart', 'purchase')]
    ).withColumn('interaction_strength', F.col('raw_strength') if c['preprocessing']['compression']['method'] == 'none' else F.sqrt(F.col('raw_strength')) if c['preprocessing']['compression']['method'] == 'sqrt' else F.log1p(F.col('raw_strength')))


def read_source(spark):
    """Frozen source exactly as Round 1 read it (same projection, same version)."""
    return spark.read.format('delta').option('versionAsOf', SOURCE_VERSION).table(SOURCE_TABLE).select('user_id', 'product_id', 'event_type', 'event_time')


def chrono_split_events(events):
    from pyspark.sql import functions as F
    cutoff = F.lit(CHRONO_CUTOFF_UTC).cast('timestamp')
    return events.where(F.col('event_time') < cutoff), events.where(F.col('event_time') >= cutoff)


def validate_chrono_source(events):
    """Round 1 source assertions (chronological split counts); returns counts."""
    from pyspark.sql import functions as F
    cutoff = F.lit(CHRONO_CUTOFF_UTC).cast('timestamp')
    bad = F.col('event_time').isNull() | F.col('event_type').isNull() | ~F.col('event_type').isin('view', 'cart', 'purchase')
    for name in ('user_id', 'product_id'):
        assert events.schema[name].dataType.simpleString() in ('bigint', 'int')
        bad = bad | F.col(name).isNull() | ~F.col(name).between(-2147483648, 2147483647)
    bad = bad | (F.col('event_time') < F.lit(OBSERVATION_START_UTC).cast('timestamp')) | (F.col('event_time') >= F.lit(OBSERVATION_END_EXCLUSIVE_UTC).cast('timestamp'))
    assert not events.where(bad).limit(1).count(), 'Invalid IDs, event type or time: no silent loss'
    assert not events.where(F.to_date('event_time') == F.lit('2020-01-02').cast('date')).limit(1).count()
    counts = events.agg(F.count('*').alias('total'), F.countDistinct('user_id').alias('users'), F.sum(F.when(F.col('event_time') < cutoff, 1).otherwise(0)).alias('training_events')).first().asDict()
    counts['holdout_events'] = counts['total'] - counts['training_events']
    got = (counts['total'], counts['users'], counts['training_events'], counts['holdout_events'])
    want = (CHRONO_EXPECTED['total_events'], CHRONO_EXPECTED['users'], CHRONO_EXPECTED['train_events'], CHRONO_EXPECTED['holdout_events'])
    assert got == want, 'source/split counts %r != expected %r' % (got, want)
    return counts


SHARED_TABLE_DDL = {
    'recommendations': """CREATE TABLE IF NOT EXISTS {name} (
        split_id STRING NOT NULL, round STRING NOT NULL, trial_id STRING NOT NULL, user_id BIGINT NOT NULL, rank INT NOT NULL,
        product_id BIGINT NOT NULL, score FLOAT NOT NULL, config_sha256 STRING NOT NULL,
        train_job_run_id STRING, train_task_run_id STRING, created_at TIMESTAMP NOT NULL)
        USING DELTA COMMENT 'Exact Top20 ALS recommendations per (round, trial_id); append-only, one write per trial'""",
    'train_runs': """CREATE TABLE IF NOT EXISTS {name} (
        split_id STRING NOT NULL, round STRING NOT NULL, trial_id STRING NOT NULL, config_json STRING NOT NULL,
        config_sha256 STRING NOT NULL, train_job_run_id STRING, train_task_run_id STRING, started_at TIMESTAMP,
        ended_at TIMESTAMP, timings_json STRING, details_json STRING, created_at TIMESTAMP NOT NULL)
        USING DELTA COMMENT 'One row per trained trial: config, run ids, stage timings, training/factor/coverage details'""",
    'results': """CREATE TABLE IF NOT EXISTS {name} (
        split_id STRING NOT NULL, round STRING NOT NULL, trial_id STRING NOT NULL, config_json STRING NOT NULL,
        metric_family STRING NOT NULL, panel STRING, outcome STRING, k INT, metric STRING NOT NULL, value DOUBLE,
        evaluated_users BIGINT, train_job_run_id STRING, eval_job_run_id STRING, eval_task_run_id STRING,
        train_timings_json STRING, eval_timings_json STRING, created_at TIMESTAMP NOT NULL)
        USING DELTA COMMENT 'Long-format ALS trial metrics (Round 1 formulas); append-only, one evaluation per (round, trial_id)'""",
    'results_summary': """CREATE TABLE IF NOT EXISTS {name} (
        split_id STRING NOT NULL, round STRING NOT NULL, trial_id STRING NOT NULL, config_json STRING NOT NULL,
        headline_json STRING NOT NULL, metrics_json STRING NOT NULL, train_job_run_id STRING, eval_job_run_id STRING,
        train_seconds DOUBLE, eval_seconds DOUBLE, created_at TIMESTAMP NOT NULL)
        USING DELTA COMMENT 'One wide row per evaluated trial: headline K=20 metrics + full metric JSON'""",
}


def ensure_shared_tables(spark):
    names = shared_table_names()
    for key, ddl in SHARED_TABLE_DDL.items():
        spark.sql(ddl.format(name=names[key]))
    return names


def trial_filter(split_id, round_label, trial_id):
    from pyspark.sql import functions as F
    return (F.col('split_id') == split_id) & (F.col('round') == round_label) & (F.col('trial_id') == trial_id)


def trial_row_count(spark, table, split_id, round_label, trial_id):
    if not spark.catalog.tableExists(table):
        return 0
    return spark.table(table).where(trial_filter(split_id, round_label, trial_id)).count()


def load_split_metadata(spark, split_id):
    """02/03 entry point: the ONLY source of split-dependent constants."""
    names = prep_table_names(split_id)
    missing = [n for n in names.values() if not spark.catalog.tableExists(n)]
    if missing:
        raise RuntimeError('Prep tables missing for split %s: %s (run its 01_prepare first)' % (split_id, missing))
    rows = spark.table(names['split_metadata']).collect()
    if len(rows) != 1 or rows[0]['split_id'] != split_id:
        raise RuntimeError('split_metadata must hold exactly one row for %s' % split_id)
    meta = rows[0].asDict()
    meta['expected_counts'] = json.loads(meta['expected_counts_json'])
    return names, meta
