"""Compare als_trial_results rows for a round against Round 1 accepted.json (read-only).

  py -3.11 validate_repro.py --round validation_r1_repro --trials initial_07 initial_18
Writes runs/<round>/metric_comparison.json.
"""
import argparse, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import als_parallel_lib as L  # noqa: E402
from launcher import api, save, load  # noqa: E402

WAREHOUSE = '5e1ac66877259ece'
R1 = HERE.parent / 'runs' / 'als_structured_search_18'


def query(sql):
    st = api('post', '/api/2.0/sql/statements', {'warehouse_id': WAREHOUSE, 'statement': sql, 'wait_timeout': '50s',
                                                 'on_wait_timeout': 'CONTINUE', 'format': 'JSON_ARRAY', 'disposition': 'INLINE'})
    import time
    while st['status']['state'] in ('PENDING', 'RUNNING'):
        time.sleep(3); st = api('get', '/api/2.0/sql/statements/' + st['statement_id'])
    if st['status']['state'] != 'SUCCEEDED':
        raise RuntimeError(st['status'])
    cols = [c['name'] for c in st['manifest']['schema']['columns']]
    rows = list(st.get('result', {}).get('data_array') or [])
    chunk = st.get('result', {})
    while chunk.get('next_chunk_index') is not None:
        chunk = api('get', '/api/2.0/sql/statements/%s/result/chunks/%s' % (st['statement_id'], chunk['next_chunk_index']))
        rows.extend(chunk.get('data_array') or [])
    assert len(rows) == st['manifest']['total_row_count'], 'incomplete result'
    return [dict(zip(cols, r)) for r in rows]


def to_rows(db_rows):
    out = []
    for r in db_rows:
        out.append({'metric_family': r['metric_family'], 'panel': r['panel'], 'outcome': r['outcome'],
                    'k': None if r['k'] is None else int(r['k']), 'metric': r['metric'],
                    'value': None if r['value'] is None else float(r['value']),
                    'evaluated_users': None if r['evaluated_users'] is None else int(r['evaluated_users'])})
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--round', required=True); ap.add_argument('--trials', nargs='+', required=True)
    ap.add_argument('--split-id', default=L.CHRONO_SPLIT_ID); args = ap.parse_args()
    report = {'round': args.round, 'split_id': args.split_id, 'tolerance': 1e-9, 'trials': {}}
    for tid in args.trials:
        db = query("SELECT metric_family, panel, outcome, k, metric, value, evaluated_users FROM %s WHERE split_id='%s' AND round='%s' AND trial_id='%s'"
                   % (L.shared_table_names()['results'], args.split_id, args.round, tid))
        acc = load(R1 / tid / 'accepted.json')
        expected = L.flatten_results(acc['metrics'], acc['extended_evaluation'])
        actual = to_rows(db)
        diff = L.compare_rows(expected, actual)
        # evaluated_users (denominators) must match exactly too
        eu_a = {L.row_key(r): r['evaluated_users'] for r in expected}; eu_b = {L.row_key(r): r['evaluated_users'] for r in actual}
        diff['evaluated_users_mismatches'] = sum(eu_a[k] != eu_b.get(k) for k in eu_a)
        diff['expected_rows'] = len(expected); diff['actual_rows'] = len(actual)
        fam = {}
        for r in expected:
            fam.setdefault(r['metric_family'], []).append(r)
        actual_index = L.index_rows(actual)
        diff['max_abs_difference_by_family'] = {f: max((abs(r['value'] - actual_index[L.row_key(r)]) for r in rs
                                                         if r['value'] is not None and actual_index.get(L.row_key(r)) is not None), default=0.0)
                                                 for f, rs in fam.items()}
        diff['round1_run_id'] = acc['run_id']
        report['trials'][tid] = diff
    report['overall_max_abs_difference'] = max(t['max_abs_difference'] for t in report['trials'].values())
    report['pass'] = all(t['count_over_1e-9'] == 0 and not t['missing'] and not t['null_mismatch'] and t['evaluated_users_mismatches'] == 0
                         for t in report['trials'].values())
    save(HERE / 'runs' / args.round / 'metric_comparison.json', report)
    print(json.dumps(report, indent=1)[:4000])


if __name__ == '__main__':
    main()
