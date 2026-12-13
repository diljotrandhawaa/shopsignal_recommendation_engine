"""Local tests for the Spark-free parts of als_parallel_lib.

Run: env -u PYTHONPATH -u PYTHONHOME py -3.11 models/parallel_pipeline/tests/test_lib.py
The Round 1 reference notebook and production metric module are only READ (exec'd
into a private namespace); they are never modified.
"""
import json, math, random, sys, traceback
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
PIPE = HERE.parent
MODELS = PIPE.parent
REF_RUN = MODELS / 'runs' / 'als_structured_search_18'
sys.path.insert(0, str(PIPE))
import als_parallel_lib as lib  # noqa: E402


def load_reference():
    ns = {'__name__': 'reference_prediction_notebook_v1'}
    code = (REF_RUN / 'prediction_notebook_v1.py').read_text(encoding='utf-8')
    exec(compile(code, 'prediction_notebook_v1.py', 'exec'), ns)
    return ns


def load_production_metrics():
    ns = {'__name__': 'production_metrics_v1'}
    code = (REF_RUN / 'production_metrics_v1.py').read_text(encoding='utf-8')
    exec(compile(code, 'production_metrics_v1.py', 'exec'), ns)
    return ns


REF = load_reference()
PROD = load_production_metrics()
PROPOSAL = json.loads((MODELS / 'structured_random_search_initial_18.json').read_bytes())


# ---------------------------------------------------------------- config
def test_round1_specs_reproduce_reference_trial_config():
    for trial in PROPOSAL['trials']:
        spec = lib.spec_from_round1_trial(trial)
        got = lib.build_config(spec, recency_reference_utc=lib.CHRONO_CUTOFF_UTC)
        ref = REF['trial_config'](trial)
        assert got['als']['parameters'] == ref['als']['parameters'], trial['trial_id']
        assert got['preprocessing']['event_type_weights'] == ref['preprocessing']['event_type_weights']
        assert got['preprocessing']['recency']['daily_retention_factor'] == ref['preprocessing']['recency']['daily_retention_factor']
        assert got['preprocessing']['recency']['half_life_days'] == ref['preprocessing']['recency']['half_life_days']
        assert got['preprocessing']['compression']['method'] == ref['preprocessing']['compression']['method']
        assert got['split']['recency_reference_utc'] == ref['split']['train_end_utc'] == ref['preprocessing']['recency']['reference_time_utc']
        assert got['data'] == ref['data']
        assert got['evaluation']['k'] == ref['evaluation']['k']
        # types preserved (int weights stay int) so Spark literal types match Round 1
        for e, v in ref['preprocessing']['event_type_weights'].items():
            assert type(got['preprocessing']['event_type_weights'][e]) is type(v)


def test_spec_json_roundtrip_is_stable():
    trial = PROPOSAL['trials'][6]
    spec = lib.spec_from_round1_trial(trial)
    again = lib.parse_spec(json.dumps(spec))
    assert again == spec
    assert lib.build_config(again, recency_reference_utc='2020-03-08T09:02:43Z') == lib.build_config(spec, recency_reference_utc='2020-03-08T09:02:43Z')


def test_spec_rejects_unknown_keys_and_bad_values():
    spec = lib.spec_from_round1_trial(PROPOSAL['trials'][0])
    for mutate in (lambda s: s.update(rnak=10), lambda s: s.update(compression='cube'),
                   lambda s: s['event_weights'].pop('cart'), lambda s: s.update(alpha=-1),
                   lambda s: s['half_life_days'].update(view=0), lambda s: s.update(trial_id='bad id!')):
        bad = json.loads(json.dumps(spec)); mutate(bad)
        try:
            lib.validate_spec(bad)
        except ValueError:
            continue
        raise AssertionError('accepted invalid spec %r' % bad)


def test_round2_candidates_convert_without_running():
    r2 = json.loads((MODELS / 'evaluation_round_2.json').read_bytes())
    specs = [lib.spec_from_round2_candidate(c, r2['fixed']) for c in r2['candidates']]
    assert len(specs) == 30 and len({s['trial_id'] for s in specs}) == 30
    for s in specs:
        lib.validate_spec(s)
        assert s['compression'] == 'sqrt' and s['alpha'] == 5 and s['rank'] == 20
        assert s['seed'] == -7777456287253977377


def test_prep_table_names_keyed_by_split_id():
    names = lib.prep_table_names('chrono_20200308')
    assert names == {k: 'customer_behavior_data.gold.als_chrono_20200308_v1_' + k
                     for k in ('train_events', 'holdout_targets', 'train_history', 'split_metadata')}
    assert lib.prep_table_names('random_8020_seed42')['train_events'].endswith('als_random_8020_seed42_v1_train_events')
    for bad in ('Chrono', 'a b', '', 'x' * 41, 'drop;table'):
        try:
            lib.prep_table_names(bad); raise AssertionError('accepted bad split_id %r' % bad)
        except ValueError:
            pass
    shared = lib.shared_table_names()
    assert shared['results'] == 'customer_behavior_data.gold.als_trial_results'


def test_build_config_takes_recency_reference_from_split_metadata():
    spec = lib.spec_from_round1_trial(PROPOSAL['trials'][17])
    c = lib.build_config(spec, recency_reference_utc='2020-04-01T00:00:00Z')
    assert c['split']['recency_reference_utc'] == '2020-04-01T00:00:00Z'
    assert c['preprocessing']['recency']['reference_time_utc'] == '2020-04-01T00:00:00Z'
    try:
        lib.build_config(spec); raise AssertionError('reference must be explicit')
    except TypeError:
        pass


def test_chrono_split_metadata_is_the_round1_split():
    m = lib.chrono_split_metadata()
    assert m['split_id'] == 'chrono_20200308' and m['recency_reference_utc'] == '2020-03-08T09:02:43Z'
    assert m['split_method'] == 'chronological_event_cutoff'
    assert json.loads(m['expected_counts_json'])['holdout_active_users'] == 34848


# ---------------------------------------------------------------- numeric (identical to reference)
def test_batched_topk_identical_to_reference_and_bruteforce():
    rng = np.random.default_rng(7)
    for rank in (3, 10):
        U = rng.standard_normal((37, rank)).astype(np.float32)
        V = rng.standard_normal((300, rank)).astype(np.float32)
        V[50] = V[10]; V[51] = V[10]  # exact ties broken by product id
        ids = rng.permutation(np.arange(1000, 1300, dtype=np.int64))
        a = lib.batched_topk(U, V, ids, k=20, user_batch=8, item_batch=64)
        b = REF['batched_topk'](U, V, ids, k=20, user_batch=8, item_batch=64)
        assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
        for r in range(len(U)):
            s = (U[r:r+1] @ V.T)[0]
            want = sorted(range(len(ids)), key=lambda j: (-float(s[j]), int(ids[j])))[:20]
            assert a[0][r].tolist() == [int(ids[j]) for j in want]


def test_factor_matrix_identical_to_reference():
    rows = [(5, [1., 2.]), (2, [3., 4.]), (9, [5., 6.])]
    a = lib.factor_matrix(rows, 2, [2, 5, 9]); b = REF['factor_matrix'](rows, 2, [2, 5, 9])
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    try:
        lib.factor_matrix(rows, 2, [2, 5]); raise AssertionError('accepted extra id')
    except ValueError:
        pass


def random_eval_fixture(seed=3, users=60, items=80):
    rnd = random.Random(seed)
    catalog = set(range(1, items + 1))
    recs = {u: rnd.sample(sorted(catalog), 20) for u in range(100, 100 + users)}
    by_event = {e: {} for e in lib.EVENTS}
    history = {}
    for u in recs:
        seen = set(rnd.sample(sorted(catalog), rnd.randint(1, 15)))
        history[u] = {'seen': seen, 'purchased': set(rnd.sample(sorted(seen), rnd.randint(0, min(4, len(seen)))))}
        for e in lib.EVENTS:
            if rnd.random() < 0.7:
                t = set(rnd.sample(sorted(catalog | {901, 902, 903}), rnd.randint(1, 12)))
                by_event[e][u] = t
    # guarantee every user active in at least one event (like the real 34,848 population)
    for u in recs:
        if not any(u in by_event[e] for e in lib.EVENTS):
            by_event['view'][u] = {1}
    return recs, by_event, history, catalog


def reference_calculate(recs, by_event, history, catalog):
    """Mirror of pipeline_runtime.calculate_local using the production module functions."""
    m = PROD
    full, grades = m['build_outcomes'](by_event)
    known = m['known_outcomes'](full, catalog)
    metrics = m['binary_panels'](recs, full, known, m['KS'])
    metrics['graded_any_interaction'] = {str(k): {'evaluated_users': len(recs), 'ndcg': math.fsum(
        m['graded_ndcg'](recs[u], grades[u], k) for u in set(full['any_interaction'])) / len(recs)} for k in m['KS']}
    return metrics, m['evaluate_extended'](recs, by_event, history, catalog)


def test_compute_metrics_identical_to_reference_pipeline():
    for seed in (1, 2, 3):
        recs, by_event, history, catalog = random_eval_fixture(seed)
        got_m, got_x = lib.compute_metrics(recs, by_event, history, catalog)
        ref_m, ref_x = reference_calculate(recs, by_event, history, catalog)
        assert got_m == ref_m
        assert got_x == ref_x
    # the reference notebook copy agrees too
    m2 = REF['binary_panels'](recs, *REF['build_outcomes'](by_event)[:1], REF['known_outcomes'](REF['build_outcomes'](by_event)[0], catalog), REF['KS'])
    assert m2 == {k: v for k, v in got_m.items() if k != 'graded_any_interaction'}


def test_reference_notebook_outcome_fixture_runs_against_lib():
    lib.outcome_fixture()


# ---------------------------------------------------------------- long-format flatten
def test_flatten_rows_roundtrip_and_null_handling():
    recs, by_event, history, catalog = random_eval_fixture(5)
    metrics, ext = lib.compute_metrics(recs, by_event, history, catalog)
    rows = lib.flatten_results(metrics, ext)
    keys = [(r['metric_family'], r['panel'], r['outcome'], r['k'], r['metric']) for r in rows]
    assert len(keys) == len(set(keys)), 'duplicate long-format keys'
    for r in rows:
        assert set(r) == set(lib.LONG_COLUMNS)
        assert r['value'] is None or isinstance(r['value'], float)
    # every numeric leaf is reachable again
    back = lib.index_rows(rows)
    assert back[('binary', 'full_targets', 'purchase', 20, 'ndcg')] == metrics['purchase']['full_targets']['20']['ndcg']
    assert back[('extended', 'all/any_interaction/all/fixed', 'any_interaction', 20, 'ndcg')] == ext['panels']['all/any_interaction/all/fixed']['at_k']['20']['ndcg']
    nonp = ext['panels']['nonpurchasers/purchase/all/fixed']['at_k']['5']['recall']
    assert nonp is None and back[('extended', 'nonpurchasers/purchase/all/fixed', 'purchase', 5, 'recall')] is None


def test_flatten_accepted_round1_counts_and_compare_zero():
    acc = json.loads((REF_RUN / 'initial_18' / 'accepted.json').read_bytes())
    rows = lib.flatten_results(acc['metrics'], acc['extended_evaluation'])
    diff = lib.compare_rows(rows, rows)
    assert diff['max_abs_difference'] == 0.0 and diff['missing'] == [] and diff['null_mismatch'] == []
    fam = {}
    for r in rows:
        fam[r['metric_family']] = fam.get(r['metric_family'], 0) + 1
    # binary 4 outcomes x 2 panels x 3 K x 6 metrics (+evaluated_users kept as column)
    assert fam['binary'] == 4 * 2 * 3 * 6
    assert fam['purchase_fixed'] == 3 * 3 and fam['graded_any_interaction'] == 3
    assert fam['extended'] == 192 * 3 * 6 and fam['extended_graded'] == 24 * 3


def test_compare_rows_detects_difference():
    acc = json.loads((REF_RUN / 'initial_07' / 'accepted.json').read_bytes())
    a = lib.flatten_results(acc['metrics'], acc['extended_evaluation'])
    b = json.loads(json.dumps(a)); b[0]['value'] += 1e-6
    d = lib.compare_rows(a, b)
    assert abs(d['max_abs_difference'] - 1e-6) < 1e-12 and d['count_over_1e-9'] == 1


def test_group_sets_matches_naive_grouping():
    rnd = random.Random(9)
    pairs = [(rnd.randint(1, 50), rnd.randint(1, 30)) for _ in range(2000)]
    users = np.array([u for u, _ in pairs], dtype=np.int64); items = np.array([p for _, p in pairs], dtype=np.int64)
    naive = {}
    for u, p in pairs:
        naive.setdefault(u, set()).add(p)
    got = lib.group_sets(users, items)
    assert got == naive and list(got) == sorted(naive)
    assert all(type(x) is int for s in got.values() for x in s) and all(type(u) is int for u in got)
    assert lib.group_sets(np.array([], np.int64), np.array([], np.int64)) == {}


def test_recs_from_arrays_validates_rank_layout():
    users = np.repeat(np.array([5, 3], np.int64), 20); ranks = np.tile(np.arange(1, 21), 2)
    items = np.arange(40, dtype=np.int64)
    recs = lib.recs_from_arrays(users, ranks, items)
    assert recs == {3: list(range(20, 40)), 5: list(range(20))}
    try:
        lib.recs_from_arrays(users, np.tile(np.arange(0, 20), 2), items); raise AssertionError('bad ranks accepted')
    except ValueError:
        pass


def test_config_row_matches_spec_json():
    spec = lib.normalize_spec({'trial_id': 'r3_x', 'event_weights': {'view': 1, 'cart': 7, 'purchase': 10},
                               'half_life_days': {'view': 1, 'cart': 4, 'purchase': 5}, 'compression': 'sqrt',
                               'alpha': 2, 'rank': 40, 'regParam': 1.0})
    row = lib.config_row('round3', spec, 3)
    cols = [c.strip().split(' ')[0] for c in lib.CONFIGS_SCHEMA.split(',')]
    assert set(row) | {'registered_at'} == set(cols)
    assert row['config_json'] == lib.spec_json(spec) and lib.parse_spec(row['config_json']) == spec
    assert (row['cart_weight'], row['purchase_half_life_days'], row['rank'], row['reg_param'], row['run_order']) == (7.0, 5.0, 40, 1.0, 3)
    try:
        lib.config_row('bad round', spec, 1); raise AssertionError('bad round accepted')
    except ValueError:
        pass


def main():
    tests = [(n, f) for n, f in globals().items() if n.startswith('test_') and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn(); print('PASS', name)
        except Exception:
            failed += 1; print('FAIL', name); traceback.print_exc()
    print('%d/%d passed' % (len(tests) - failed, len(tests)))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
