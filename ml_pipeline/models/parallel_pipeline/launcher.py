"""Local deploy/job/launch tool for the parallel ALS pipeline. No credentials are printed.

  py -3.11 launcher.py deploy                      # upload lib + 3 notebooks, byte readback
  py -3.11 launcher.py create-jobs                 # create (or verify) inner + outer jobs
  py -3.11 launcher.py specs-round1 --trials initial_07 initial_18 --out configs/x.json
  py -3.11 launcher.py specs-round2 --out configs/round2.json        # conversion only
  py -3.11 launcher.py register --round R --configs configs/x.json  # trial settings -> als_trial_configs
  py -3.11 launcher.py launch --round R --concurrency 4             # one launch runs every registered trial
  py -3.11 launcher.py status --run-id <outer run id>               # task timeline -> runs/<round>/
"""
import argparse, base64, hashlib, json, os, subprocess, sys, tempfile, time, uuid
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

HERE = Path(__file__).resolve().parent
MODELS = HERE.parent
sys.path.insert(0, str(HERE))
import als_parallel_lib as L  # noqa: E402

DB = r'C:/Users/<your-user>/AppData/Local/Microsoft/WinGet/Packages/Databricks.DatabricksCLI_Microsoft.Winget.Source_8wekyb3d8bbwe/databricks.exe'
PROFILE = 'trial'
WS = '/Users/<your-user>/customer_behavior_models/parallel_pipeline'
NOTEBOOKS = ['01_prepare_chronological_data', '01b_list_trials', '02_train_recommend_trial', '03_evaluate_trial']
LIB = 'als_parallel_lib.py'
INNER_NAME = 'als_trial_train_then_evaluate'
OUTER_NAME = 'als_parallel_trial_sweep'
STATE = HERE / 'state'
MAX_CONCURRENCY = 5


def utc():
    return datetime.now(timezone.utc).isoformat()


def sha(b):
    return hashlib.sha256(b).hexdigest()


def save(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, default=str) + '\n', encoding='utf-8'); os.replace(tmp, path)


def load(path):
    return json.loads(Path(path).read_bytes())


def api(method, path, body=None):
    cmd = [DB, 'api', method, path, '-p', PROFILE]
    tmp = None
    if body is not None:
        fd, tmp = tempfile.mkstemp(suffix='.json', dir=os.environ.get('TMPDIR') or None)
        with os.fdopen(fd, 'w', encoding='utf-8') as f:
            json.dump(body, f)
        cmd += ['--json', '@' + tmp.replace('\\', '/')]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, encoding='utf-8', timeout=300)
    finally:
        if tmp:
            os.unlink(tmp)
    if r.returncode:
        raise RuntimeError('API %s %s failed: %s' % (method, path, (r.stderr or r.stdout).strip()[:3000]))
    return json.loads(r.stdout or '{}')


def export(path, fmt='SOURCE'):
    return base64.b64decode(api('get', '/api/2.0/workspace/export?path=' + quote(path, safe='') + '&format=' + fmt)['content'])


# ------------------------------------------------------------------ deploy
def deploy(args):
    api('post', '/api/2.0/workspace/mkdirs', {'path': WS})
    listing = {o['path']: o for o in api('get', '/api/2.0/workspace/list?path=' + quote(WS, safe='')).get('objects', [])}
    receipt = {'workspace_folder': WS, 'deployed_at_utc': utc(), 'objects': []}
    items = [(LIB, WS + '/' + LIB, 'AUTO', None)] + [(n + '.py', WS + '/' + n, 'SOURCE', 'PYTHON') for n in NOTEBOOKS]
    for local, remote, fmt, lang in items:
        raw = (HERE / local).read_bytes()
        if remote in listing and not args.update:
            current = export(remote, 'SOURCE' if fmt == 'SOURCE' else 'AUTO')
            if current.rstrip() != raw.rstrip():
                raise SystemExit('%s exists with different bytes; rerun with --update to replace (backup is exported first)' % remote)
        else:
            if remote in listing:
                old = export(remote, 'SOURCE' if fmt == 'SOURCE' else 'AUTO')
                bdir = HERE / 'backups' / ('workspace_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
                bdir.mkdir(parents=True, exist_ok=True); (bdir / local).write_bytes(old)
            body = {'path': remote, 'format': fmt, 'content': base64.b64encode(raw).decode(), 'overwrite': remote in listing}
            if lang:
                body['language'] = lang
            api('post', '/api/2.0/workspace/import', body)
        back = export(remote, 'SOURCE' if fmt == 'SOURCE' else 'AUTO')
        ok = back.rstrip() == raw.rstrip()
        receipt['objects'].append({'local': local, 'remote': remote, 'local_sha256': sha(raw), 'readback_sha256': sha(back),
                                   'byte_equal_except_trailing_newline': ok, 'exact_byte_equal': back == raw})
        if not ok:
            raise SystemExit('Readback mismatch for ' + remote)
    save(STATE / 'deployment.json', receipt); print(json.dumps(receipt, indent=1))


# ------------------------------------------------------------------ jobs
def env_spec():
    return [{'environment_key': 'als_env', 'spec': {'environment_version': '4'}}]


def notebook_task(key, name, depends=None, extra=None):
    task = {'task_key': key, 'notebook_task': {'notebook_path': WS + '/' + name, 'source': 'WORKSPACE',
            'base_parameters': dict({'job_run_id': '{{job.run_id}}', 'task_run_id': '{{task.run_id}}'}, **(extra or {}))},
            'timeout_seconds': 3600, 'max_retries': 0, 'retry_on_timeout': False, 'environment_key': 'als_env'}
    if depends:
        task['depends_on'] = [{'task_key': d} for d in depends]
    return task


def inner_settings():
    return {'name': INNER_NAME, 'max_concurrent_runs': 20, 'queue': {'enabled': True},
            'description': 'One ALS trial: 02 train+recommend then 03 evaluate (evaluate starts as soon as this trial\'s training finishes). Invoked per trial by ' + OUTER_NAME + '.',
            'parameters': [{'name': 'split_id', 'default': L.CHRONO_SPLIT_ID}, {'name': 'round', 'default': ''},
                           {'name': 'trial_id', 'default': ''}, {'name': 'config_json', 'default': ''}],
            'tasks': [notebook_task('train', '02_train_recommend_trial'),
                      notebook_task('evaluate', '03_evaluate_trial', depends=['train'])],
            'environments': env_spec(),
            'tags': {'project': 'customer_behavior_als', 'pipeline': 'parallel_pipeline'}}


def outer_settings(inner_job_id, concurrency, prepare_notebook=NOTEBOOKS[0]):
    if not 1 <= concurrency <= MAX_CONCURRENCY:
        raise ValueError('concurrency must be 1..%d (workspace slot limit)' % MAX_CONCURRENCY)
    return {'name': OUTER_NAME, 'max_concurrent_runs': 1, 'queue': {'enabled': True},
            'description': 'Prepare split once (skips if prepared), list the round\'s trials from ' + L.CONFIGS_TABLE + ', then for_each trial run ' + INNER_NAME + ' with bounded concurrency (one continuous queue).',
            'parameters': [{'name': 'split_id', 'default': L.CHRONO_SPLIT_ID}, {'name': 'round', 'default': ''}],
            'tasks': [notebook_task('prepare', prepare_notebook),
                      notebook_task('list_trials', '01b_list_trials', depends=['prepare'],
                                    extra={'split_id': '{{job.parameters.split_id}}', 'round': '{{job.parameters.round}}'}),
                      {'task_key': 'trials', 'depends_on': [{'task_key': 'list_trials'}],
                       'for_each_task': {'inputs': '{{tasks.list_trials.values.trial_ids}}', 'concurrency': concurrency,
                                         'task': {'task_key': 'trial', 'run_job_task': {'job_id': inner_job_id, 'job_parameters': {
                                             'split_id': '{{job.parameters.split_id}}', 'round': '{{job.parameters.round}}',
                                             'trial_id': '{{input}}', 'config_json': ''}}}}}],
            'environments': env_spec(),
            'tags': {'project': 'customer_behavior_als', 'pipeline': 'parallel_pipeline'}}


def find_job(name):
    found = [j for j in api('get', '/api/2.2/jobs/list?name=' + quote(name, safe='')).get('jobs', []) if j['settings']['name'] == name]
    if len(found) > 1:
        raise SystemExit('Multiple jobs named %s' % name)
    return found[0]['job_id'] if found else None


def create_jobs(args):
    jobs = load(STATE / 'jobs.json') if (STATE / 'jobs.json').exists() else {}
    inner = find_job(INNER_NAME)
    if inner is None:
        inner = api('post', '/api/2.2/jobs/create', inner_settings())['job_id']
    outer = find_job(OUTER_NAME)
    if outer is None:
        outer = api('post', '/api/2.2/jobs/create', outer_settings(inner, args.concurrency))['job_id']
    jobs.update(inner_job_id=inner, inner_name=INNER_NAME, outer_job_id=outer, outer_name=OUTER_NAME, updated_at_utc=utc())
    save(STATE / 'jobs.json', jobs)
    for jid in (inner, outer):
        save(STATE / ('job_%s.json' % jid), api('get', '/api/2.2/jobs/get?job_id=%s' % jid))
    print(json.dumps(jobs, indent=1))


def set_concurrency(outer, inner, concurrency):
    current = api('get', '/api/2.2/jobs/get?job_id=%s' % outer)
    tasks = {t['task_key']: t for t in current['settings']['tasks']}
    have = tasks['trials']['for_each_task'].get('concurrency')
    if have != concurrency or 'list_trials' not in tasks:
        api('post', '/api/2.2/jobs/reset', {'job_id': outer, 'new_settings': outer_settings(inner, concurrency)})
    return have


# ------------------------------------------------------------------ specs
def specs_round1(args):
    p = load(MODELS / 'structured_random_search_initial_18.json')
    by_id = {t['trial_id']: t for t in p['trials']}
    specs = [L.spec_from_round1_trial(by_id[t]) for t in args.trials]
    save(args.out, specs); print('wrote %d specs to %s' % (len(specs), args.out))


def specs_round2(args):
    r2 = load(MODELS / 'evaluation_round_2.json')
    specs = [L.spec_from_round2_candidate(c, r2['fixed']) for c in r2['candidates']]
    save(args.out, specs); print('wrote %d specs to %s (NOT launched)' % (len(specs), args.out))


# ------------------------------------------------------------------ launch / status
WAREHOUSE = '5e1ac66877259ece'


def sql(statement):
    st = api('post', '/api/2.0/sql/statements', {'warehouse_id': WAREHOUSE, 'statement': statement, 'wait_timeout': '50s',
                                                 'on_wait_timeout': 'CONTINUE', 'format': 'JSON_ARRAY', 'disposition': 'INLINE'})
    while st['status']['state'] in ('PENDING', 'RUNNING'):
        time.sleep(3); st = api('get', '/api/2.0/sql/statements/' + st['statement_id'])
    if st['status']['state'] != 'SUCCEEDED':
        raise RuntimeError('SQL failed: %s' % json.dumps(st['status'])[:2000])
    return st.get('result', {}).get('data_array') or []


def _lit(v):
    if v is None:
        return 'NULL'
    if isinstance(v, str):
        return "'" + v.replace('\\', '\\\\').replace("'", "\\'") + "'"
    return repr(v)


def register(args):
    """Write a round's trial settings to als_trial_configs (refuses if the round already has rows)."""
    specs = [L.normalize_spec(s) for s in load(args.configs)]
    rows = [L.config_row(args.round, s, i) for i, s in enumerate(specs, 1)]
    if len({r['trial_id'] for r in rows}) != len(rows):
        raise SystemExit('duplicate trial_id in configs')
    sql('CREATE TABLE IF NOT EXISTS %s (%s) USING DELTA' % (L.CONFIGS_TABLE, L.CONFIGS_SCHEMA))
    existing = int(sql("SELECT count(*) FROM %s WHERE round = %s" % (L.CONFIGS_TABLE, _lit(args.round)))[0][0])
    if existing:
        raise SystemExit('Round %s already has %d registered trials; refusing to add more' % (args.round, existing))
    cols = [c.strip().split(' ')[0] for c in L.CONFIGS_SCHEMA.split(',')]
    values = ',\n'.join('(' + ', '.join('current_timestamp()' if c == 'registered_at' else _lit(r[c]) for c in cols) + ')' for r in rows)
    sql('INSERT INTO %s (%s) VALUES\n%s' % (L.CONFIGS_TABLE, ', '.join(cols), values))
    back = sql("SELECT trial_id, config_sha256 FROM %s WHERE round = %s" % (L.CONFIGS_TABLE, _lit(args.round)))
    if {(t, h) for t, h in back} != {(r['trial_id'], r['config_sha256']) for r in rows}:
        raise SystemExit('Readback mismatch after registering round %s' % args.round)
    save(HERE / 'runs' / args.round / 'registered.json', {'at_utc': utc(), 'configs': str(args.configs), 'trials': len(rows),
                                                         'trial_ids': [r['trial_id'] for r in rows]})
    print('registered %d trials for round %s in %s' % (len(rows), args.round, L.CONFIGS_TABLE))


def launch(args):
    jobs = load(STATE / 'jobs.json')
    n = int(sql("SELECT count(*) FROM %s WHERE round = %s" % (L.CONFIGS_TABLE, _lit(args.round)))[0][0])
    if not n:
        raise SystemExit('No trials registered for round %s; run register first' % args.round)
    folder = HERE / 'runs' / args.round
    intent_path = folder / 'launch_intent.json'
    if intent_path.exists() and not args.new_launch:
        raise SystemExit('A launch intent already exists for round %s; inspect %s (use --new-launch for a deliberate second launch)' % (args.round, intent_path))
    previous = set_concurrency(jobs['outer_job_id'], jobs['inner_job_id'], args.concurrency)
    body = {'job_id': jobs['outer_job_id'], 'idempotency_token': 'alspar-' + uuid.uuid4().hex,
            'job_parameters': {'split_id': args.split_id, 'round': args.round}}
    save(intent_path, {'requested_at_utc': utc(), 'body': body, 'registered_trials': n, 'concurrency': args.concurrency,
                       'previous_concurrency': previous})
    response = api('post', '/api/2.2/jobs/run-now', body)
    save(folder / 'launch.json', {'run_id': response['run_id'], 'submitted_at_utc': utc(), 'registered_trials': n,
                                  'concurrency': args.concurrency, 'outer_job_id': jobs['outer_job_id'], 'inner_job_id': jobs['inner_job_id']})
    print(json.dumps(response))


def ms(v):
    return None if not v else datetime.fromtimestamp(v / 1000, timezone.utc).isoformat()


def status(args):
    jobs = load(STATE / 'jobs.json')
    outer = api('get', '/api/2.2/jobs/runs/get?run_id=%s' % args.run_id)
    rnd = next((p['value'] for p in outer.get('job_parameters', []) if p['name'] == 'round'), 'unknown')
    folder = HERE / 'runs' / rnd
    save(folder / 'outer_run.json', outer)
    timeline = {'outer_run_id': args.run_id, 'state': outer['state'], 'outer_start': ms(outer.get('start_time')),
                'outer_end': ms(outer.get('end_time')), 'tasks': [], 'trials': []}
    for t in outer.get('tasks', []):
        timeline['tasks'].append({'task_key': t['task_key'], 'run_id': t['run_id'], 'state': t['state'],
                                  'start': ms(t.get('start_time')), 'end': ms(t.get('end_time'))})
        if t['task_key'] == 'trials':
            fe = api('get', '/api/2.2/jobs/runs/get?run_id=%s' % t['run_id'])
            save(folder / 'for_each_run.json', fe)
            timeline['for_each_stats'] = t.get('for_each_task', {}).get('stats') or fe.get('for_each_task', {}).get('stats')
            inner_runs = api('get', '/api/2.2/jobs/runs/list?job_id=%s&limit=25' % jobs['inner_job_id']).get('runs', [])
            by_trial = {}
            for r in inner_runs:
                params = {p['name']: p.get('value') for p in r.get('job_parameters', [])}
                if params.get('round') == rnd and r.get('start_time', 0) >= outer.get('start_time', 0):
                    by_trial.setdefault(params.get('trial_id'), r['run_id'])
            timeline['iterations'] = [{'iteration_run_id': it['run_id'], 'state': it['state'], 'start': ms(it.get('start_time')),
                                       'end': ms(it.get('end_time'))} for it in fe.get('iterations', [])]
            for trial_id, child in sorted(by_trial.items()):
                inner = api('get', '/api/2.2/jobs/runs/get?run_id=%s' % child)
                save(folder / ('inner_run_%s.json' % child), inner)
                entry = {'trial_id': trial_id, 'inner_run_id': child, 'state': inner['state'], 'tasks': {}}
                for task in inner.get('tasks', []):
                    entry['tasks'][task['task_key']] = {'run_id': task['run_id'], 'state': task['state'],
                        'start_ms': task.get('start_time'), 'end_ms': task.get('end_time'),
                        'start': ms(task.get('start_time')), 'end': ms(task.get('end_time')),
                        'setup_ms': task.get('setup_duration'), 'execution_ms': task.get('execution_duration')}
                    if task['state'].get('result_state') and args.outputs:
                        try:
                            out = api('get', '/api/2.2/jobs/runs/get-output?run_id=%s' % task['run_id'])
                            save(folder / ('task_output_%s.json' % task['run_id']), out)
                            nb = out.get('notebook_output', {})
                            entry['tasks'][task['task_key']]['notebook_result'] = json.loads(nb['result']) if nb.get('result') else out.get('error')
                        except Exception as e:  # output read failure is recorded, not fatal
                            entry['tasks'][task['task_key']]['output_error'] = str(e)[:500]
                timeline['trials'].append(entry)
    save(folder / 'timeline.json', timeline)
    print(json.dumps(timeline, indent=1, default=str)[:6000])


def dry_run_eval(args):
    """One-off diagnostic runs of 03 in dry_run_compare mode (no writes) for already-evaluated trials."""
    folder = HERE / 'runs' / args.round / 'eval_dry_runs'
    out = {}
    for tid in args.trials:
        body = {'run_name': 'als_eval_dry_run_%s_%s' % (args.round, tid), 'idempotency_token': 'alsdry-' + uuid.uuid4().hex,
                'timeout_seconds': 3600, 'environments': env_spec(),
                'tasks': [{'task_key': 'evaluate_dry_run', 'environment_key': 'als_env', 'max_retries': 0, 'timeout_seconds': 3600,
                           'notebook_task': {'notebook_path': WS + '/03_evaluate_trial', 'source': 'WORKSPACE',
                                             'base_parameters': {'split_id': args.split_id, 'round': args.round, 'trial_id': tid,
                                                                 'dry_run_compare': 'true'}}}]}
        save(folder / ('%s_intent.json' % tid), body)
        out[tid] = api('post', '/api/2.2/jobs/runs/submit', body)['run_id']
    save(folder / 'submitted.json', out); print(json.dumps(out))


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest='cmd', required=True)
    d = sub.add_parser('deploy'); d.add_argument('--update', action='store_true'); d.set_defaults(f=deploy)
    c = sub.add_parser('create-jobs'); c.add_argument('--concurrency', type=int, default=2); c.set_defaults(f=create_jobs)
    s1 = sub.add_parser('specs-round1'); s1.add_argument('--trials', nargs='+', required=True); s1.add_argument('--out', required=True); s1.set_defaults(f=specs_round1)
    s2 = sub.add_parser('specs-round2'); s2.add_argument('--out', required=True); s2.set_defaults(f=specs_round2)
    rg = sub.add_parser('register'); rg.add_argument('--round', required=True); rg.add_argument('--configs', required=True); rg.set_defaults(f=register)
    la = sub.add_parser('launch'); la.add_argument('--round', required=True)
    la.add_argument('--concurrency', type=int, default=2); la.add_argument('--split-id', default=L.CHRONO_SPLIT_ID)
    la.add_argument('--new-launch', action='store_true'); la.set_defaults(f=launch)
    dr = sub.add_parser('dry-run-eval'); dr.add_argument('--round', required=True); dr.add_argument('--trials', nargs='+', required=True)
    dr.add_argument('--split-id', default=L.CHRONO_SPLIT_ID); dr.set_defaults(f=dry_run_eval)
    st = sub.add_parser('status'); st.add_argument('--run-id', required=True); st.add_argument('--outputs', action='store_true'); st.set_defaults(f=status)
    args = ap.parse_args(); args.f(args)


if __name__ == '__main__':
    main()
