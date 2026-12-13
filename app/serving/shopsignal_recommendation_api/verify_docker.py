"""Real Docker acceptance for the ShopSignal API container (adapted from verify_live.py).

Run from this folder with the project venv (needs Docker Desktop):
    .\\.venv\\Scripts\\python.exe verify_docker.py
It generates a throwaway API key in memory (never printed or written to disk), starts the compose
service on 127.0.0.1:8767 with that key in the child-process environment only, runs the HTTP checks
(health, 401s, 422s, unknown 404, known customer vs direct inference, all 100 logged samples), inspects
the image for secrets/non-root/healthcheck, then stops and removes ONLY the compose test container/network.
The image is kept. Evidence: evidence/docker_acceptance.json (no secrets).
Does NOT touch the Windows-venv service on 8766 and never runs serve.py (no duplicate-port test here).
"""
from pathlib import Path
import hashlib
import io
import json
import os
import re
import secrets
import subprocess
import tarfile
import time

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent
IMAGE = 'shopsignal-recommendation-api:1.0.0'
PROJECT = 'shopsignalapitest'
HOST_PORT = os.environ.get('SHOPSIGNAL_HOST_PORT', '8767')
BASE = 'http://127.0.0.1:' + HOST_PORT
MODEL_ID = 'm-2438387700cc46afb50fd76707e4c01e'


def run(cmd, env=None, timeout=600, check=True):
    result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=timeout)
    if check and result.returncode != 0:
        raise RuntimeError('Command failed: %s (exit %s): %s' % (cmd[:3], result.returncode, result.stderr[-800:]))
    return result


def main():
    results, timings = [], {}

    def check(name, condition):
        if not condition:
            raise AssertionError(name)
        results.append(name)

    key = secrets.token_urlsafe(32)  # throwaway; memory + child env only
    base_env = {k: v for k, v in os.environ.items() if k not in ('API_KEY', 'SHOPSIGNAL_MODEL_PATH', 'SHOPSIGNAL_METADATA_PATH')}
    env = dict(base_env, API_KEY=key, SHOPSIGNAL_HOST_PORT=HOST_PORT)
    compose = ['docker', 'compose', '-p', PROJECT, '-f', 'docker-compose.yml']

    # --- image-level checks (before any container) ---
    img = json.loads(run(['docker', 'image', 'inspect', IMAGE]).stdout)[0]
    cfg = img['Config']
    check('image_runs_as_non_root_user', cfg.get('User') not in (None, '', 'root', '0'))
    check('image_env_has_no_api_key', not any(e.split('=', 1)[0] == 'API_KEY' for e in cfg.get('Env', [])))
    check('image_has_healthcheck_on_health', 'Healthcheck' in cfg and '/health' in ' '.join(cfg['Healthcheck']['Test']))
    history = run(['docker', 'history', '--no-trunc', '--format', '{{.CreatedBy}}', IMAGE]).stdout
    check('image_history_has_no_api_key_value', 'API_KEY=' not in history and key not in history)
    check('image_history_no_databricks_tokens', 'dapi' not in history and 'DATABRICKS_TOKEN' not in history)

    # Layer scan: forbidden filenames + any credential markers in app-owned paths.
    t0 = time.monotonic()
    saved = subprocess.run(['docker', 'save', IMAGE], capture_output=True, timeout=600, check=True).stdout
    forbidden_names = {'.databrickscfg', 'api_key', '.env', 'config.share', 'server.json'}
    hits, app_files, scanned = [], [], 0
    with tarfile.open(fileobj=io.BytesIO(saved)) as outer:
        for member in outer.getmembers():
            if not member.isfile():
                continue
            data = outer.extractfile(member).read()
            try:
                inner = tarfile.open(fileobj=io.BytesIO(data))
            except tarfile.TarError:
                continue
            scanned += 1
            with inner:
                for m in inner.getmembers():
                    name = m.name
                    base = name.rsplit('/', 1)[-1]
                    if base in forbidden_names or '.databricks' in name or name.startswith(('root/.', 'home/app/.')) and base not in ('.bashrc', '.profile', '.bash_logout', '.wget-hsts'):  # .wget-hsts: base-image HSTS cache, not a credential
                        hits.append(name)
                    if name.startswith('app/') and m.isfile():
                        app_files.append(name)
                        content = inner.extractfile(m).read()
                        if key.encode() in content or re.search(rb'dapi[0-9a-f]{32}', content) or b'DATABRICKS_TOKEN' in content:
                            hits.append('secret-marker:' + name)
    del saved
    timings['layer_scan_seconds'] = round(time.monotonic() - t0, 1)
    if hits:
        print('layer scan hits:', hits[:20])
    check('image_layers_no_credential_files', not hits)
    check('image_app_contains_only_code_and_model', all(
        f.startswith(('app/model/', 'app/runtime')) or f in ('app/app.py', 'app/docker_serve.py', 'app/model_metadata.json', 'app/requirements.lock.txt')
        for f in app_files) and 'app/model/artifacts/als_arrays.npz' in app_files)
    check('image_no_venv_cache_or_tests', not any(x in f for f in app_files for x in ('.venv', '__pycache__', 'download_cache', 'evidence/', 'test_api.py')))

    # --- missing key must fail clearly ---
    no_key = run(['docker', 'run', '--rm', IMAGE], env=base_env, timeout=120, check=False)
    check('container_without_api_key_exits_nonzero', no_key.returncode == 2 and 'API_KEY is not set' in no_key.stderr)
    compose_no_key = run(compose + ['config'], env=dict(base_env), check=False)
    check('compose_without_api_key_refuses', compose_no_key.returncode != 0 and 'Set API_KEY' in compose_no_key.stderr)

    # --- start the service ---
    t0 = time.monotonic()
    run(compose + ['up', '-d', '--no-build'], env=env, timeout=300)
    container = run(compose + ['ps', '-q', 'api'], env=env).stdout.strip()
    try:
        deadline = time.monotonic() + 180
        health_state = None
        while time.monotonic() < deadline:
            health_state = run(['docker', 'inspect', '--format', '{{.State.Health.Status}}', container]).stdout.strip()
            if health_state == 'healthy':
                break
            time.sleep(2)
        timings['start_to_healthy_seconds'] = round(time.monotonic() - t0, 1)
        check('docker_healthcheck_healthy', health_state == 'healthy')
        uid = run(['docker', 'exec', container, 'id', '-u']).stdout.strip()
        check('container_process_non_root', uid not in ('', '0'))
        pyver = run(['docker', 'exec', container, 'python', '-c', 'import platform;print(platform.python_version())']).stdout.strip()
        ports = json.loads(run(['docker', 'inspect', '--format', '{{json .NetworkSettings.Ports}}', container]).stdout)
        bindings = ports.get('8000/tcp') or []
        check('published_loopback_only', bindings and all(b['HostIp'] == '127.0.0.1' and b['HostPort'] == HOST_PORT for b in bindings))
        logs = run(['docker', 'logs', container]).stdout + run(['docker', 'logs', container]).stderr
        check('container_logs_do_not_contain_key', key not in logs)

        session = requests.Session()
        session.trust_env = False
        headers = {'X-API-Key': key}
        health = session.get(BASE + '/health', timeout=5)
        check('health_ready', health.status_code == 200 and health.json() == {'ready': True})
        identity = session.get(BASE + '/model', headers=headers, timeout=10)
        check('model_identity', identity.status_code == 200 and identity.json()['model_id'] == MODEL_ID
              and identity.json()['trial_id'] == 'trial18_reference')
        check('model_auth_missing_401', session.get(BASE + '/model', timeout=10).status_code == 401)
        check('recommend_auth_missing_401', session.post(BASE + '/recommend', json={'user_id': 604577625}, timeout=10).status_code == 401)
        check('recommend_auth_wrong_401', session.post(BASE + '/recommend', headers={'X-API-Key': 'wrong'}, json={'user_id': 604577625}, timeout=10).status_code == 401)
        bad = [{'user_id': True}, {'user_id': 1.25}, {'user_id': '604577625'}, {'user_id': 0}, {'user_id': -1}, {'user_id': 2**63},
               {'user_id': 604577625, 'k': True}, {'user_id': 604577625, 'k': 0}, {'user_id': 604577625, 'k': 21},
               {'user_id': 604577625, 'k': 2.5}, {'user_id': 604577625, 'k': '10'}, {'user_id': 604577625, 'other': 1}]
        for i, body in enumerate(bad):
            check('invalid_input_422_' + str(i), session.post(BASE + '/recommend', headers=headers, json=body, timeout=10).status_code == 422)
        check('unknown_user_404', session.post(BASE + '/recommend', headers=headers, json={'user_id': 1}, timeout=10).status_code == 404)
        docs = session.get(BASE + '/docs', timeout=10)
        check('docs_ready_no_key', docs.status_code == 200 and key not in docs.text)

        import mlflow
        import mlflow.pyfunc
        mlflow.set_tracking_uri((ROOT / 'runtime/mlruns').as_uri())
        mlflow.set_registry_uri((ROOT / 'runtime/mlruns').as_uri())
        mlflow.tracing.disable()
        model = mlflow.pyfunc.load_model(str(ROOT / 'model'))
        uid_demo = 604577625
        direct = model.predict(pd.DataFrame({'user_id': pd.Series([uid_demo], dtype='int64')}), params={'k': 10, 'exclude_seen': False})
        response = session.post(BASE + '/recommend', headers=headers, json={'user_id': uid_demo, 'k': 10}, timeout=20)
        check('known_customer_200', response.status_code == 200)
        payload = response.json()
        rows = payload['recommendations']
        check('known_customer_top_product_1004856', rows[0]['product_id'] == 1004856 and abs(rows[0]['score'] - 0.8142696619033813) < 1e-5)
        check('container_matches_host_direct_ids', [r['product_id'] for r in rows] == direct.product_id.tolist())
        np.testing.assert_allclose([r['score'] for r in rows], direct.score.to_numpy(), rtol=1e-5, atol=1e-6)
        check('container_matches_host_direct_scores', True)

        sample = json.loads((ROOT / 'evidence/sample_100_users.json').read_text())
        max_difference = 0.0
        t1 = time.monotonic()
        for i, user in enumerate(sample['user_ids']):
            r = session.post(BASE + '/recommend', headers=headers, json={'user_id': user, 'k': 20}, timeout=20)
            check('logged_sample_' + str(user), r.status_code == 200 and [v['product_id'] for v in r.json()['recommendations']] == sample['product_ids'][i])
            actual = np.array([v['score'] for v in r.json()['recommendations']])
            np.testing.assert_allclose(actual, sample['scores'][i], rtol=1e-5, atol=1e-6)
            max_difference = max(max_difference, float(np.max(np.abs(actual - np.array(sample['scores'][i])))))
        timings['logged_sample_100_requests_seconds'] = round(time.monotonic() - t1, 2)
    finally:
        down = run(compose + ['down', '--remove-orphans'], env=env, timeout=180, check=False)
    gone = run(['docker', 'ps', '-a', '--filter', 'id=' + container, '-q'], check=False).stdout.strip() if container else ''
    check('test_container_removed', down.returncode == 0 and gone == '')
    check('image_kept', run(['docker', 'image', 'inspect', IMAGE], check=False).returncode == 0)

    evidence = {
        'status': 'passed', 'checks_passed': len(results), 'checks': results,
        'image': {'tag': IMAGE, 'id': img['Id'], 'size_bytes': img['Size'], 'size_mb': round(img['Size'] / 1e6, 1),
                  'base': 'python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64',
                  'user': cfg.get('User'), 'healthcheck': cfg['Healthcheck']['Test'], 'layers_scanned': scanned},
        'container': {'python_version': pyver, 'uid': uid, 'host_binding': BASE, 'health': health_state, 'removed_after_test': True},
        'model_uri': identity.json()['model_uri'], 'run_id': identity.json()['run_id'],
        'customer_demo': payload, 'logged_sample_count': len(sample['user_ids']), 'logged_sample_ids_exact': True,
        'max_absolute_score_difference': max_difference, 'score_tolerance': {'rtol': 1e-5, 'atol': 1e-6},
        'timings': timings,
        'test_key_handling': 'secrets.token_urlsafe(32) generated in memory by verify_docker.py, passed only via child-process env to docker compose; never printed or written; container removed afterwards; no .env file created.',
        'source_hashes': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(ROOT.glob('*.py')) + [ROOT / 'Dockerfile', ROOT / 'docker-compose.yml', ROOT / '.dockerignore']},
        'not_tested_here': ['remote/cloud deployment', 'UI service', 'duplicate-port protection (serve.py-only feature)'],
    }
    text = json.dumps(evidence, indent=2)
    assert key not in text
    (ROOT / 'evidence/docker_acceptance.json').write_text(text, encoding='utf-8')
    print(json.dumps({k: evidence[k] for k in ('status', 'checks_passed', 'max_absolute_score_difference', 'timings')} | {'image': evidence['image'], 'container': evidence['container']}, indent=2))


if __name__ == '__main__':
    main()
