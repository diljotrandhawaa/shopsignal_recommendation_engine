"""Static + toy tests for pipelines/train_eval_mlflow. No Spark, no Databricks. Run from anywhere:

    env -u PYTHONPATH -u PYTHONHOME py -3.11 tests/test_static.py                 (numpy needed)
    .venv_local_tests/Scripts/python.exe tests/test_static.py                     (+ real MLflow pyfunc round trip)

Checks:
  1. notebooks/modules parse; Databricks header + cell separators; config stays a plain module
  2. pipeline_config.DEFAULTS <-> databricks.yml variables <-> job parameters <-> notebook widgets
  3. trial18_reference is the default and equals the reference notebook's Trial 18 recipe + split defaults
  4. spec validation accepts the reference/example trials, rejects unknown keys and out-of-range values
  5. strength formula + compression on toy rows vs a hand-computed value and the reference functions
  6. split assignment code is the reference expression (xxhash64 + pmod, same key columns)
  7. Top-K and every metric equal models/als_random_split_80_20_jan_mar.py and parallel_pipeline/als_parallel_lib.py
  8. MLflow metric naming on the saved reference result.json (expected numbers)
  9. structural checks on the saved reference recommendations (targets were not saved)
 10. pyfunc model wrapper: predict == exact Top-K; real mlflow save/load if mlflow is installed
"""
import ast
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import traceback

import numpy as np

sys.dont_write_bytecode = True  # never drop __pycache__ into this folder or the read-only source folders
HERE = os.path.dirname(os.path.abspath(__file__))
PIPE = os.path.dirname(HERE)
ROOT = os.path.dirname(os.path.dirname(PIPE))
REF_NOTEBOOK = os.path.join(ROOT, 'models', 'als_random_split_80_20_jan_mar.py')
REF_RUN = os.path.join(ROOT, 'models', 'runs', 'als_random_split_001', 'artifacts')
sys.path.insert(0, PIPE)
sys.path.insert(1, os.path.join(ROOT, 'models', 'parallel_pipeline'))
import pipeline_config as cfg  # noqa: E402
import als_trial_lib as lib  # noqa: E402
import als_parallel_lib as par  # noqa: E402

NOTEBOOKS = ['01_prepare_random_split.py', '02_train_evaluate_trial.py']
RESULTS = []


def read(*parts):
    with open(os.path.join(*parts), encoding='utf-8') as fh:
        return fh.read()


def load_reference():
    """Exec the reference notebook source into a private namespace (pyspark is imported lazily there)."""
    ns = {'__name__': 'reference_random_split_notebook'}
    exec(compile(read(REF_NOTEBOOK), REF_NOTEBOOK, 'exec'), ns)
    return ns


REF = load_reference()


def test(fn):
    try:
        out = fn()
        RESULTS.append(('SKIP' if out == 'SKIP' else 'PASS', fn.__name__, ''))
    except Exception as exc:  # noqa: BLE001
        RESULTS.append(('FAIL', fn.__name__, '%s: %s\n%s' % (type(exc).__name__, exc, traceback.format_exc(limit=3))))
    return fn


def yaml_variables(text):
    """Tiny parser for the `variables:` block of databricks.yml (name -> default string)."""
    out, cur, inside = {}, None, False
    for line in text.splitlines():
        if line.startswith('variables:'):
            inside = True; continue
        if inside and line and not line.startswith(' '):
            break
        m = re.match(r'^  ([a-z_]+):\s*$', line)
        if inside and m:
            cur = m.group(1); continue
        m = re.match(r'^    default:\s*(.*)$', line)
        if inside and cur and m:
            v = m.group(1).strip()
            if (v.startswith('"') and v.endswith('"')) or (v.startswith("'") and v.endswith("'")):
                v = v[1:-1]
            out[cur] = v
    return out


def widget_names(src):
    names = set()
    for m in re.finditer(r'cfg\.get_params\(dbutils,\s*\[(.*?)\]\)', src, re.S):
        names |= set(re.findall(r'"([a-z_]+)"', m.group(1)))
    return names


# 1 -------------------------------------------------------------------------
@test
def notebooks_parse_and_have_header():
    for name in NOTEBOOKS:
        src = read(PIPE, name)
        ast.parse(src, filename=name)
        assert src.splitlines()[0] == '# Databricks notebook source', name
        assert src.count('# COMMAND ----------') >= 3, name
        assert 'import pipeline_config as cfg' in src and 'import als_trial_lib as lib' in src, name
    for mod in ('pipeline_config.py', 'als_trial_lib.py'):
        src = read(PIPE, mod)
        ast.parse(src)
        assert not src.startswith('# Databricks notebook source'), mod + ' must stay a plain module'
    for f in os.listdir(os.path.join(PIPE, 'trials')):
        json.loads(read(PIPE, 'trials', f))


# 2 -------------------------------------------------------------------------
@test
def defaults_match_bundle_job_and_widgets():
    variables = yaml_variables(read(PIPE, 'databricks.yml'))
    job = read(PIPE, 'resources', 'train_eval_job.yml')
    params = re.findall(r'- \{name: ([a-z_]+), default: "\$\{var\.([a-z_]+)\}"\}', job)
    assert all(a == b for a, b in params), 'job parameter must use the variable of the same name'
    job_params = [a for a, _ in params]
    assert len(job_params) == len(set(job_params))
    assert set(job_params) == set(variables) - {'concurrency'}, set(job_params) ^ (set(variables) - {'concurrency'})
    for name in job_params:
        if name == 'trial_ids':
            continue
        assert name in cfg.DEFAULTS, name
        assert variables[name] == cfg.DEFAULTS[name], (name, variables[name], cfg.DEFAULTS[name])
    # trial_id is NOT a job parameter (the for_each supplies it); job default runs only Trial 18.
    assert 'trial_id' not in job_params
    assert json.loads(variables['trial_ids']) == ['trial18_reference']
    assert 1 <= int(variables['concurrency']) <= 5 and int(variables['concurrency']) == 4
    assert 'inputs: "{{job.parameters.trial_ids}}"' in job and 'concurrency: ${var.concurrency}' in job
    assert 'trial_id: "{{input}}"' in job
    assert 'depends_on: [{task_key: prepare}]' in job
    for key in ('new_cluster', 'existing_cluster_id', 'job_cluster_key'):
        assert key not in job, 'serverless job must not set ' + key
    for path in re.findall(r'notebook_path: \.\./(\S+)', job):
        assert os.path.exists(os.path.join(PIPE, path)), path
    assert sorted(re.findall(r'notebook_path: \.\./(\S+)', job)) == sorted(NOTEBOOKS)
    # every widget is a DEFAULTS key; every job parameter a notebook reads is declared as a widget there
    w1 = widget_names(read(PIPE, NOTEBOOKS[0])); w2 = widget_names(read(PIPE, NOTEBOOKS[1]))
    assert (w1 | w2) <= set(cfg.DEFAULTS), (w1 | w2) - set(cfg.DEFAULTS)
    assert set(cfg.DEFAULTS) <= (w1 | w2), set(cfg.DEFAULTS) - (w1 | w2)
    assert {'catalog', 'gold_schema', 'input_table', 'work_schema', 'split_mode', 'split_seed', 'train_fraction',
            'recency_reference_utc', 'exclude_training_pairs', 'mode'} <= w1
    assert {'trial_id', 'trials_file', 'round', 'mlflow_experiment', 'register_model_name', 'teammate'} <= w2
    assert cfg.resolve_split_id(dict(cfg.DEFAULTS)) == 'random_event_seed226_tf80'
    assert cfg.is_reference_split(dict(cfg.DEFAULTS))
    cfg.check_params({k: v for k, v in cfg.DEFAULTS.items()})
    for bad in ({'mode': 'append'}, {'split_mode': 'chrono'}, {'train_fraction': '1.0'},
                {'exclude_training_pairs': 'yes'}, {'recency_reference_utc': '2020-04-01'}):
        try:
            cfg.check_params(dict(bad)); raise AssertionError('accepted %r' % bad)
        except ValueError:
            pass
    assert cfg.resolve_experiment(cfg.DEFAULTS, 'a@b.com') == '/Users/a@b.com/data226_als_random_split'
    assert cfg.split_tables(cfg.DEFAULTS, 'random_event_seed226_tf80')['train_events'] == \
        'customer_behavior_data.ml.als_random_event_seed226_tf80_v1_train_events'


# 3 -------------------------------------------------------------------------
@test
def trial18_is_default_and_matches_reference_recipe():
    assert cfg.DEFAULTS['trial_id'] == 'trial18_reference' and cfg.DEFAULTS['trials_file'] == ''
    spec, source = lib.load_trial_spec('trial18_reference', os.path.join(PIPE, 'trials'))
    assert source == 'trials/trial18_reference.json'
    d = REF['DEFAULT_PARAMS']
    assert spec['event_weights'] == d['preprocessing']['event_weights'] == {'view': 1.0, 'cart': 3.0, 'purchase': 10.0}
    assert spec['half_life_days'] == d['preprocessing']['half_life_days'] == {'view': 1.0, 'cart': 1.0, 'purchase': 7.0}
    assert spec['compression'] == d['preprocessing']['compression'] == 'sqrt'
    als = lib.als_params(spec)
    assert als == d['als'], (als, d['als'])  # rank 20, alpha 5, regParam 0.1, maxIter 10, seed, blocks 10, nan, implicit
    assert als['seed'] == -7777456287253977377
    # split + recommend defaults equal the reference notebook
    assert cfg.DEFAULTS['split_mode'] == d['split']['method']
    assert int(cfg.DEFAULTS['split_seed']) == d['split']['seed'] == 226
    assert float(cfg.DEFAULTS['train_fraction']) == d['split']['train_fraction']
    assert lib.HASH_BUCKETS == d['split']['hash_buckets']
    assert cfg.DEFAULTS['recency_reference_utc'] == d['preprocessing']['recency_reference_utc']
    assert (cfg.DEFAULTS['exclude_training_pairs'] == 'true') == d['recommend']['exclude_training_pairs']
    assert lib.TOP_K == d['recommend']['k'] and lib.USER_BATCH == d['recommend']['user_batch']
    assert list(lib.KS) == d['evaluate']['ks']
    assert cfg.EXPECTED_SOURCE == d['data']['expected_counts']
    # daily retention identical to the reference make_config
    assert lib.daily_retention(spec) == REF['make_config']()['preprocessing']['daily_retention']


# 4 -------------------------------------------------------------------------
@test
def spec_validation_accepts_reference_rejects_bad():
    spec, _ = lib.load_trial_spec('trial18_reference', os.path.join(PIPE, 'trials'))
    assert lib.normalize_spec(spec) == par.normalize_spec(spec), 'normalization differs from als_parallel_lib'
    assert lib.normalize_spec(json.loads(lib.spec_json(spec))) == spec
    example = json.loads(read(PIPE, 'trials', 'trials_example.json'))
    for t in example['trials']:
        s, src = lib.load_trial_spec(t['trial_id'], os.path.join(PIPE, 'trials'), 'trials/trials_example.json')
        assert s == lib.normalize_spec(t) and src == 'trials/trials_example.json'
    assert example['trials'][0] == json.loads(read(PIPE, 'trials', 'trial18_reference.json'))
    inline, src = lib.load_trial_spec('', '', '', json.dumps(spec))
    assert inline == spec and src == 'inline_json'
    for call in (lambda: lib.load_trial_spec('other_id', '', '', json.dumps(spec)),
                 lambda: lib.load_trial_spec('missing', os.path.join(PIPE, 'trials'), 'trials/trials_example.json')):
        try:
            call(); raise AssertionError('accepted mismatched/missing trial')
        except (ValueError, KeyError):
            pass
    mutations = [lambda s: s.update(rnak=10), lambda s: s.update(weights={}), lambda s: s.update(compression='cube'),
                 lambda s: s['event_weights'].pop('cart'), lambda s: s['event_weights'].update(click=1.0),
                 lambda s: s.update(alpha=0), lambda s: s.update(alpha=1001), lambda s: s.update(rank=0),
                 lambda s: s.update(rank=501), lambda s: s.update(rank=20.0), lambda s: s.update(rank=True),
                 lambda s: s.update(maxIter=0), lambda s: s.update(maxIter=101), lambda s: s.update(regParam=-0.1),
                 lambda s: s['half_life_days'].update(view=0), lambda s: s['half_life_days'].update(purchase=4000),
                 lambda s: s['event_weights'].update(view=-1), lambda s: s['event_weights'].update(view=float('nan')),
                 lambda s: s.update(implicitPrefs=False), lambda s: s.update(coldStartStrategy='drop'),
                 lambda s: s.update(seed='7'), lambda s: s.update(trial_id='bad id!'), lambda s: s.pop('rank')]
    for mutate in mutations:
        bad = json.loads(json.dumps(spec)); mutate(bad)
        try:
            lib.normalize_spec(bad)
        except ValueError:
            continue
        raise AssertionError('accepted invalid spec %r' % bad)
    flat = lib.flatten_params(spec)
    assert flat['event_weights.purchase'] == 10.0 and flat['half_life_days.purchase'] == 7.0 and flat['rank'] == 20
    assert set(flat) == {'alpha', 'checkpointInterval', 'coldStartStrategy', 'compression', 'implicitPrefs', 'label',
                         'maxIter', 'nonnegative', 'numItemBlocks', 'numUserBlocks', 'rank', 'regParam', 'seed', 'trial_id',
                         'event_weights.view', 'event_weights.cart', 'event_weights.purchase',
                         'half_life_days.view', 'half_life_days.cart', 'half_life_days.purchase'}, sorted(flat)


# 5 -------------------------------------------------------------------------
@test
def strength_formula_matches_hand_value_and_reference():
    spec, _ = lib.load_trial_spec('trial18_reference', os.path.join(PIPE, 'trials'))
    # One pair: view 2 days old, cart 1 day old, purchase 7 days old (Trial 18 half-lives 1/1/7):
    # 1*0.5**2 + 3*0.5**1 + 10*0.5**1 = 0.25 + 1.5 + 5 = 6.75 ; sqrt(6.75) = 2.598076211353316
    rows = [('view', 2.0), ('cart', 1.0), ('purchase', 7.0)]
    assert math.isclose(lib.pair_strength_value(rows, spec), 2.598076211353316, rel_tol=1e-12)
    assert math.isclose(lib.pair_strength_value(rows, dict(spec, compression='none')), 6.75, rel_tol=1e-12)
    assert math.isclose(lib.pair_strength_value(rows, dict(spec, compression='log1p')), math.log1p(6.75), rel_tol=1e-12)
    # compression AFTER summing: sqrt(a+b) != sqrt(a)+sqrt(b)
    assert not math.isclose(lib.pair_strength_value(rows, spec), sum(math.sqrt(lib.event_contribution_value(e, a, spec)) for e, a in rows))
    c = REF['make_config']()
    rnd = random.Random(5)
    for _ in range(200):
        ev = [(rnd.choice(lib.EVENTS), rnd.uniform(0, 90)) for _ in range(rnd.randint(1, 6))]
        for comp in lib.COMPRESSIONS:
            ref = REF['compress_value'](sum(REF['event_contribution_value'](e, a, c) for e, a in ev), comp)
            assert lib.pair_strength_value(ev, dict(spec, compression=comp)) == ref
    # Spark expression body is the reference one (same create_map / pow / unix_micros / groupBy / compression)
    norm = lambda s: re.sub(r'\s+', '', s)
    lib_src = norm(read(PIPE, 'als_trial_lib.py')); ref_src = norm(read(REF_NOTEBOOK))
    for snippet in ["age_days=(F.unix_micros(ref)-F.unix_micros(F.col('event_time')))/F.lit(86400000000.0)",
                    "contributions=train.withColumn('contribution',weights[F.col('event_type')]*F.pow(retention[F.col('event_type')],age_days))",
                    "F.sum('contribution').alias('raw_strength')",
                    "assertnottrain.where(F.col('event_time')>ref).limit(1).count(),'Eventaftertherecencyreferencetime'"]:
        assert snippet in lib_src and snippet in ref_src, snippet


# 6 -------------------------------------------------------------------------
@test
def split_assignment_is_reference_expression():
    norm = lambda s: re.sub(r'\s+', '', s)
    lib_src = norm(read(PIPE, 'als_trial_lib.py')); ref_src = norm(read(REF_NOTEBOOK))
    assert "key=[F.col('user_id'),F.col('product_id')]" in lib_src and "key=[F.col('user_id'),F.col('product_id')]" in ref_src
    assert "key+=[F.col('event_type'),F.col('event_time')]" in lib_src and "key+=[F.col('event_type'),F.col('event_time')]" in ref_src
    assert "bucket=F.pmod(F.xxhash64(F.lit(seed),*key),F.lit(hash_buckets))" in lib_src
    assert "bucket=F.pmod(F.xxhash64(F.lit(s['seed']),*key),F.lit(s['hash_buckets']))" in ref_src
    assert "returnbucket<F.lit(int(round(train_fraction*hash_buckets)))" in lib_src
    assert "returnbucket<F.lit(int(round(s['train_fraction']*s['hash_buckets'])))" in ref_src
    nb = norm(read(PIPE, '01_prepare_random_split.py'))
    assert "SEED=int(params[\"split_seed\"])" in nb and "lib.split_column(params[\"split_mode\"],SEED,FRACTION)" in nb
    code = '\n'.join(l for l in (read(PIPE, '01_prepare_random_split.py') + read(PIPE, 'als_trial_lib.py')).splitlines()
                     if not l.lstrip().startswith('#'))
    for forbidden in ('.randomSplit(', 'F.rand(', '.sample('):
        assert forbidden not in code, forbidden
    assert int(round(0.8 * lib.HASH_BUCKETS)) == 800000


# 7 -------------------------------------------------------------------------
def toy_factors(rng, n_users, n_items, rank, ties=True):
    U = rng.integers(-3, 4, size=(n_users, rank)).astype(np.float32)   # small ints -> many exact ties
    V = rng.integers(-3, 4, size=(n_items, rank)).astype(np.float32)
    if not ties:
        U += rng.random(U.shape, dtype=np.float32); V += rng.random(V.shape, dtype=np.float32)
    vids = np.sort(rng.choice(np.arange(1000, 100000), size=n_items, replace=False)).astype(np.int64)
    uids = np.sort(rng.choice(np.arange(1, 50000), size=n_users, replace=False)).astype(np.int64)
    return uids, U, vids, V


@test
def topk_matches_reference_and_parallel_lib():
    rng = np.random.default_rng(226)
    for ties in (True, False):
        uids, U, vids, V = toy_factors(rng, 300, 700, 4, ties)
        excl_none = [np.empty(0, np.int64) for _ in range(len(U))]
        a_ids, a_sc = lib.masked_topk(U, V, vids, excl_none, 20, 64)
        r_ids, r_sc = REF['masked_topk'](U, V, vids, excl_none, 20, 64)
        p_ids, p_sc, _ = par.batched_topk(U, V, vids, k=20, user_batch=32, item_batch=128)
        assert np.array_equal(a_ids, r_ids) and np.array_equal(a_sc, r_sc)
        assert np.array_equal(a_ids, p_ids) and np.array_equal(a_sc, p_sc)
        for i in range(len(U)):  # order: score desc, then product id asc
            pairs = list(zip((-a_sc[i]).tolist(), a_ids[i].tolist()))
            assert pairs == sorted(pairs) and len(set(a_ids[i].tolist())) == 20
        # exclusions (exclude_training_pairs=True path)
        hist = {int(u): set(rng.choice(vids, size=rng.integers(0, 15), replace=False).tolist()) for u in uids}
        users = set(rng.choice(uids, size=120, replace=False).tolist())
        sel, ids_ex, sc_ex = lib.recommend(U, uids, V, vids, users, hist, k=20, exclude_seen=True, user_batch=50)
        rows = np.searchsorted(uids, sel)
        ex = [np.searchsorted(vids, np.array(sorted(hist[int(u)]), dtype=np.int64)) for u in sel]
        r_ids, r_sc = REF['masked_topk'](U[rows], V, vids, ex, 20, 256)
        assert np.array_equal(ids_ex, r_ids) and np.array_equal(sc_ex, r_sc)
        assert all(not (set(ids_ex[i].tolist()) & hist[int(u)]) for i, u in enumerate(sel))
        sel2, ids_in, _ = lib.recommend(U, uids, V, vids, users, hist, k=20, exclude_seen=False)
        assert np.array_equal(ids_in, REF['masked_topk'](U[rows], V, vids, [np.empty(0, np.int64)] * len(sel), 20, 256)[0])
        fa = lib.factor_arrays([(int(u), U[i].tolist()) for i, u in reversed(list(enumerate(uids)))], 4)
        fr = REF['factor_arrays']([(int(u), U[i].tolist()) for i, u in reversed(list(enumerate(uids)))], 4)
        assert np.array_equal(fa[0], fr[0]) and np.array_equal(fa[1], fr[1]) and np.array_equal(fa[0], uids)


@test
def metrics_match_reference_and_parallel_lib():
    rnd = random.Random(7)
    catalog = set(range(1, 60))
    recs = {u: rnd.sample(range(1, 80), 20) for u in range(1, 200)}
    by_event = {e: {u: set(rnd.sample(range(1, 90), rnd.randint(1, 8))) for u in range(1, 200) if rnd.random() < 0.7}
                for e in lib.EVENTS}
    users = set(range(1, 180))   # some holdout users not evaluated (no training events)
    targets = lib.build_targets(by_event, users)
    # reference collect_holdout_targets semantics: per event sets + any_interaction union, evaluated users only
    for u in users:
        union = set().union(*[by_event[e].get(u, set()) for e in lib.EVENTS])
        assert targets['any_interaction'].get(u, set()) == union
    assert set(targets['view']) <= users
    for outcome, by_user in targets.items():
        for u, rel in by_user.items():
            for k in lib.KS:
                a = lib.user_metrics(recs[u], rel, k)
                assert a == REF['user_metrics'](recs[u], rel, k)
                p = par.user_metrics(recs[u], rel, k)
                assert all(math.isclose(a[m], p[m], rel_tol=1e-12, abs_tol=1e-15) for m in lib.METRICS)
    ours = lib.evaluate_rankings(recs, targets, lib.KS, catalog)
    assert ours == REF['evaluate_rankings'](recs, targets, list(lib.KS), catalog)
    # parallel summarize_rankings averages the same per-user values (sum/len vs fsum/len -> tiny float diffs)
    for outcome in lib.OUTCOMES:
        p = par.summarize_rankings(recs, targets[outcome], lib.KS)
        for k in lib.KS:
            for m in lib.METRICS:
                assert math.isclose(ours[outcome]['at_k'][str(k)][m], p[str(k)][m], rel_tol=1e-12)
            assert p[str(k)]['evaluated_users'] == ours[outcome]['evaluated_users']
    # hand-computed toy: recs [1,2,3,4,5], targets {2,5,9}, K=5
    m = lib.user_metrics([1, 2, 3, 4, 5], {2, 5, 9}, 5)
    assert m['precision'] == 2 / 5 and m['recall'] == 2 / 3 and m['hit_rate'] == 1.0 and m['mrr'] == 0.5
    assert math.isclose(m['map'], (1 / 2 + 2 / 5) / 3)
    assert math.isclose(m['ndcg'], (1 / math.log2(3) + 1 / math.log2(6)) / (1 + 1 / math.log2(3) + 1 / math.log2(4)))
    g = lib.group_sets(np.array([3, 1, 3, 1, 3]), np.array([9, 8, 9, 7, 5]))
    assert g == {1: {7, 8}, 3: {5, 9}}


# 8 -------------------------------------------------------------------------
@test
def mlflow_metric_names_on_reference_result():
    result = json.loads(read(REF_RUN, 'result.json'))
    flat = lib.mlflow_metrics(result['metrics'])
    assert len(flat) == 4 * (2 + 3 * 6), len(flat)
    assert round(flat['any_interaction.hit_rate.at_5'], 4) == 0.7831
    assert round(flat['any_interaction.hit_rate.at_10'], 4) == 0.8475
    assert round(flat['any_interaction.hit_rate.at_20'], 4) == 0.8922
    assert round(flat['purchase.hit_rate.at_20'], 4) == 0.6003
    assert flat['any_interaction.evaluated_users'] == 39849.0
    assert all(re.fullmatch(r'(view|cart|purchase|any_interaction)\.(\w+\.at_(5|10|20)|evaluated_users|target_pairs)', k) for k in flat)
    s = result['split']
    exp = cfg.EXPECTED_SPLIT
    assert (s['train']['events'], s['train']['pairs'], s['train']['users'], s['train']['products']) == \
        (exp['train_events'], exp['train_pairs'], exp['train_users'], exp['train_products'])
    assert (s['holdout']['events'], s['holdout']['pairs'], s['holdout']['users'], s['holdout']['products']) == \
        (exp['holdout_events'], exp['holdout_pairs'], exp['holdout_users'], exp['holdout_products'])
    assert s['holdout_pairs_also_in_train'] == exp['holdout_pairs_also_in_train']
    assert result['users']['evaluated'] == exp['evaluated_users']
    assert result['source_counts'] == cfg.EXPECTED_SOURCE


# 9 -------------------------------------------------------------------------
@test
def reference_recommendations_structure():
    shards = sorted(f for f in os.listdir(REF_RUN) if f.startswith('recommendations_'))
    users, products, n = [], set(), 0
    for f in shards:
        d = json.loads(read(REF_RUN, f))
        assert len(d['user_ids']) == len(d['product_ids']) == len(d['scores'])
        for u, ids, sc in zip(d['user_ids'], d['product_ids'], d['scores']):
            assert len(ids) == 20 and len(set(ids)) == 20 and all(map(math.isfinite, sc))
            pairs = list(zip([-x for x in sc], ids))
            assert pairs == sorted(pairs), 'not (score desc, product id asc) for user %s' % u
            products.update(ids); n += 1
        users += d['user_ids']
    result = json.loads(read(REF_RUN, 'result.json'))
    assert n == len(set(users)) == result['coverage']['recommended_users'] == 39849
    assert len(products) == result['coverage']['unique_recommended_products'] == 452


# 10 ------------------------------------------------------------------------
@test
def pyfunc_wrapper_equals_exact_topk():
    import pandas as pd
    rng = np.random.default_rng(1)
    uids, U, vids, V = toy_factors(rng, 50, 200, 5, ties=True)
    hist = {int(u): set(rng.choice(vids, size=6, replace=False).tolist()) for u in uids}
    tmp = tempfile.mkdtemp(dir=os.environ.get('TMPDIR') or None)
    try:
        path = lib.save_model_arrays(os.path.join(tmp, 'als_arrays.npz'), uids, U, vids, V, hist)
        m = lib.ALSTopKModel(default_exclude_seen=False); m._load(path)
        want_users = [int(uids[3]), int(uids[0]), 999999999]  # unknown user -> no rows
        out = m.predict(None, pd.DataFrame({'user_id': want_users}))
        assert set(out['user_id']) == {int(uids[0]), int(uids[3])} and len(out) == 40
        sel, ids, sc = lib.recommend(U, uids, V, vids, {int(uids[0]), int(uids[3])}, hist, k=20)
        assert out['product_id'].tolist() == ids.reshape(-1).tolist() and out['rank'].tolist() == list(range(1, 21)) * 2
        out_ex = m.predict(None, pd.DataFrame({'user_id': [int(uids[0])]}), params={'k': 5, 'exclude_seen': True})
        assert len(out_ex) == 5 and not set(out_ex['product_id']) & hist[int(uids[0])]
        assert m.predict(None, pd.DataFrame({'user_id': [5]})).empty
        try:
            import mlflow  # noqa: F401
        except ImportError:
            print('  (mlflow not installed in this interpreter: real save/load round trip skipped)')
            return
        os.environ.setdefault('MLFLOW_DISABLE_AGENT_HINT', '1')
        example = pd.DataFrame({'user_id': np.array([int(uids[0]), int(uids[3])], dtype=np.int64)})
        sig = lib.model_signature(default_exclude_seen=False)
        assert sig.inputs.input_names() == ['user_id'] and sig.outputs.input_names() == ['user_id', 'rank', 'product_id', 'score']
        dest = os.path.join(tmp, 'model')
        mlflow.pyfunc.save_model(dest, python_model=lib.ALSTopKModel(default_exclude_seen=False),
                                 artifacts={'als_arrays': path}, code_paths=[os.path.join(PIPE, 'als_trial_lib.py')],
                                 input_example=example, signature=sig, pip_requirements=['numpy', 'pandas'])
        loaded = mlflow.pyfunc.load_model(dest)
        got = loaded.predict(example)
        assert got['product_id'].tolist() == m.predict(None, example)['product_id'].tolist()
        assert loaded.metadata.get_params_schema().to_dict()[0]['name'] == 'k'
        got5 = loaded.predict(example, params={'k': 5, 'exclude_seen': True})
        assert len(got5) == 10 and not set(got5[got5.user_id == int(uids[0])]['product_id']) & hist[int(uids[0])]
        print('  (real mlflow %s pyfunc save/load/predict round trip OK)' % mlflow.__version__)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == '__main__':
    for status, name, detail in RESULTS:
        print('%s  %s%s' % (status, name, ('\n' + detail) if detail else ''))
    failed = [r for r in RESULTS if r[0] == 'FAIL']
    print('\n%d passed, %d failed, %d skipped' % (sum(r[0] == 'PASS' for r in RESULTS), len(failed),
                                                   sum(r[0] == 'SKIP' for r in RESULTS)))
    sys.exit(1 if failed else 0)
