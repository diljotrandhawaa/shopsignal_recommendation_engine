"""Read-only Trial18 artifact download. Never logs credentials or signed URLs."""
from pathlib import Path
import hashlib
import json
import os
import sys

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parents[1] / 'models/runs/teammate_five_model_comparison'
MODEL_URI = 'models:/m-2438387700cc46afb50fd76707e4c01e'
MODEL_ID = MODEL_URI.split('/')[-1]
RUN_ID = 'ffc3d7ce7735454bbb98327be474b2b4'

def main():
    os.environ['DATABRICKS_CONFIG_PROFILE'] = 'dhruvin'
    os.environ['MLFLOW_TRACKING_URI'] = 'databricks://dhruvin'
    import mlflow.artifacts
    target = ROOT / 'model'
    if not (target / 'artifacts/als_arrays.npz').exists():
        try:
            local = mlflow.artifacts.download_artifacts(artifact_uri=MODEL_URI, tracking_uri='databricks://dhruvin', dst_path=str(ROOT / 'download_cache'))
            import shutil
            shutil.copytree(local, target, dirs_exist_ok=True)
            method = 'official_mlflow'
        except Exception as exc:
            # Do not emit exception text: transport failures can contain signed URLs.
            print('Official downloader unavailable:', type(exc).__name__, '; using verified read-only artifact API')
            sys.path.insert(0, str(SOURCE))
            from dbx import api
            from verify_artifacts import download_model, download_run
            import urllib.parse
            def walk(directory=''):
                result = api('get', '/api/2.0/mlflow/logged-models/' + MODEL_ID + '/artifacts/directories?artifact_directory_path=' + urllib.parse.quote(directory))
                assert not result.get('next_page_token')
                for obj in result.get('files', []):
                    path = obj['path']
                    assert not Path(path).is_absolute() and '..' not in Path(path).parts
                    if obj.get('is_dir'):
                        walk(path)
                    else:
                        dest = target / path
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        dest.write_bytes(download_model(MODEL_ID, path))
            walk()
            method = 'verified_mlflow_artifact_api'
    else:
        method = 'reuse_local'
    sys.path.insert(0, str(SOURCE))
    from verify_artifacts import download_run
    evidence = ROOT / 'evidence'
    evidence.mkdir(exist_ok=True)
    for path in ['recommendations/sample_100_users.json']:
        dest = evidence / Path(path).name
        if not dest.exists():
            try:
                dest.write_bytes(download_run(RUN_ID, path))
            except Exception as exc:
                print('Sample unavailable:', type(exc).__name__)
    hashes = {str(p.relative_to(target)).replace('\\', '/'): hashlib.sha256(p.read_bytes()).hexdigest() for p in target.rglob('*') if p.is_file()}
    expected = json.loads((SOURCE / 'receipts/trial18_reference_arrays_integrity.json').read_text())['sha256']
    assert hashes['artifacts/als_arrays.npz'] == expected
    required = ['MLmodel', 'python_model.pkl', 'code/als_trial_lib.py', 'artifacts/als_arrays.npz', 'requirements.txt', 'conda.yaml', 'python_env.yaml']
    assert all(x in hashes for x in required)
    (evidence / 'artifact_manifest.json').write_text(json.dumps({'model_uri': MODEL_URI, 'run_id': RUN_ID, 'method': method, 'hashes': hashes}, indent=2))
    print('Complete deployable artifact verified:', len(hashes), 'files; arrays hash matches prior independent receipt')

if __name__ == '__main__':
    main()
