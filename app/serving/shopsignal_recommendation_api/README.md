# ShopSignal local recommendation API

## What is running

A separate local FastAPI backend using the **actual saved MLflow factors**, not a precomputed recommendation lookup. No UI changes, training, Spark, jobs, SQL warehouses, paid provisioning, remote writes, tunnels or firewall changes.

- Base URL on this computer: `http://127.0.0.1:8766`
- Interactive contract: `http://127.0.0.1:8766/docs` (opened and browser-verified).
- Source: `models:/m-2438387700cc46afb50fd76707e4c01e`
- Source run: `ffc3d7ce7735454bbb98327be474b2b4`
- Workspace: `https://<workspace-host>`, CLI profile `dhruvin`.
- Trial: `trial18_reference` (Round 1 Trial18 recipe).
- Default policy: **`exclude_seen=False`**, matching the logged random-event evaluation. Already-seen products remain eligible. This is not a novelty-only recommender.

`model/` is the complete downloaded MLflow package (original MLmodel, pickle, code, arrays, input examples and environment metadata). Official `mlflow.artifacts.download_artifacts` succeeded with `tracking_uri='databricks://dhruvin'`. The arrays SHA-256 matches the earlier independent receipt. `evidence/artifact_manifest.json` contains all original file hashes. Loading a pickle executes packaged code: only install trusted, operator-controlled artifacts.

## Run on Windows

From this directory in PowerShell:

```powershell
.\.venv\Scripts\python.exe serve.py
```

For a new machine, copy this subtree including `model/` through an approved private channel, then create an isolated environment:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.lock.txt
.\.venv\Scripts\python.exe serve.py
```

`requirements.lock.txt` pins the complete tested local environment; `requirements.txt` lists direct dependencies. The original logged requirements are preserved inside `model/`. Runtime uses `mlflow-skinny` 3.12.0, NumPy 2.3.4, pandas 2.3.3 and cloudpickle 3.1.1; **no pyspark**. Python 3.11.9 was tested successfully. The model was logged on Python 3.12.3, so MLflow emits a version warning; actual inference and all 100 logged samples were verified on the installed interpreter. There is also an upstream wrapper type-hint warning and TestClient/AnyIO deprecation warning; no production artifact was edited to suppress these.

`serve.py` reserves an exclusive loopback socket before creating the application/key. A duplicate launch fails rather than replacing the live key. It uses one worker, no reload, and no access logging of requests. Model inference is serialized by a lock. Port defaults to 8766; `SHOPSIGNAL_PORT` can select another unused port. Do not restart unrelated services on 8501/8502.

## Authentication

Send **`X-API-Key`** on `POST /recommend` and `GET /model`. `/health`, `/docs` and `/openapi.json` are public local metadata only.

- Set `API_KEY` in the backend process environment for a stable integration secret.
- If absent, startup generates a secure random per-run key in `%LOCALAPPDATA%\shopsignal_api_runtime\api_key` (outside this OneDrive project). Contents are never printed or embedded in source, docs, evidence or logs.
- `SHOPSIGNAL_RUNTIME_DIR` can relocate the generated key. Keep that directory private and outside synced/version-controlled folders. Windows inherits the current user's LocalAppData permissions; this is not an encrypted vault.
- Restarting without a fixed `API_KEY` rotates the key. Stop with Ctrl+C in the owning terminal, or stop only the PID recorded in `runtime/server.json` after verifying its command/port.
- Keep the key **server-side** in the teammate's UI backend/proxy. Never put it in browser JavaScript, URLs, source control or a screenshot. The browser docs contain an empty Authorize field, not a prefilled key.

For the local server-side client, load the generated key without displaying it:

```powershell
$env:API_KEY = [IO.File]::ReadAllText("$env:LOCALAPPDATA\shopsignal_api_runtime\api_key")
$env:API_BASE_URL = "http://127.0.0.1:8766"
.\.venv\Scripts\python.exe client.py --user-id 604577625 --k 10
Remove-Item Env:API_KEY
```

This loads an existing generated secret; do not paste secrets into chat. For stable deployments inject `API_KEY` through the host's secret mechanism.

## Endpoint contract

### GET /health

`200 {"ready":true}` only after model load succeeds. `503 {"detail":"Model is unavailable"}` if unavailable. A load failure keeps the server available for readiness checks but does not allow recommendations.

### GET /model (authenticated)

Returns the actual descriptor's `model_id`, `model_uri`, `run_id`, `trial_id`, `exclude_seen`, `k_range`, saved `config` and `evaluation`. Trial18 metrics are **offline random-event holdout ranking metrics**, not measured sales uplift, prospective temporal validation or probabilities. This endpoint does not recompute aggregate evaluation.

### POST /recommend (authenticated)

JSON request:

```json
{"user_id":604577625,"k":10}
```

`user_id`: strict positive signed-64-bit JSON integer. `k`: strict JSON integer from 1 to 20 inclusive, default 10. Booleans, strings, fractional values and extra fields are rejected. No request can select a model path, model URI, exclusion policy or credentials.

Successful response shape (the first item below is a verified actual prediction; the real request returns all 10 items):

```json
{
  "model_id":"m-2438387700cc46afb50fd76707e4c01e",
  "trial_id":"trial18_reference",
  "user_id":604577625,
  "k":10,
  "recommendations":[
    {"rank":1,"product_id":1004856,"score":0.8142696619033813}
  ]
}
```

The complete actual response is saved at `evidence/live_acceptance.json` under `customer_demo`. Output must contain exactly K unique products, ranks 1..K, finite descending scores and the requested user. Scores are raw ALS ranking scores, not purchase probabilities; no invented product names, metadata or business claims are added. Ties retain the packaged wrapper's order; cross-platform BLAS can affect near-ties. This machine reproduced all sampled product IDs exactly, with scores compared at `rtol=1e-5, atol=1e-6`.

| Status | Meaning |
|---|---|
| 401 | Missing/wrong `X-API-Key` |
| 404 | User has no learned factor; no cold-start fallback implemented |
| 422 | Invalid request |
| 503 | Model unavailable |
| 500 | Safe generic inference/output-validation failure; internal exception strings withheld |

## Replace the model without UI code changes

Set `SHOPSIGNAL_MODEL_PATH` to an operator-selected **local directory**, then restart this service. It must contain a compatible trusted MLflow pyfunc with the same `user_id` / `k` / `exclude_seen` and output contract plus `model_id` in MLmodel. Set `SHOPSIGNAL_METADATA_PATH` to a matching JSON sidecar (same shape as `model_metadata.json`) for its trial/config/evaluation. If metadata's `model_id` does not match, its trial/config/evaluation are returned as null instead of falsely labeling a replacement as Trial18. No automatic remote retrieval occurs at startup.

## Teammate UI handoff

1. UI backend/proxy calls `/recommend` with server-side key; render returned product IDs and scores.
2. Handle 404 as unknown customer, 422 as input validation, 503 as unavailable. Do not replace these with fabricated recommendations.
3. Fetch `/model` server-side for identity/config if needed. Preserve the random-split limitation in any metric display.
4. `127.0.0.1` means **this host**, not the teammate's computer. Copy/run the service on their machine or separately authorize an authenticated reachable deployment. No remote accessibility has been created or tested.
5. CORS is **disabled by default**. An explicitly approved direct-browser deployment can set comma-separated `SHOPSIGNAL_CORS_ORIGINS`, e.g. an exact localhost UI origin. Wildcard CORS is rejected. CORS is not authentication; embedding the key in a browser remains discouraged. No UI implementation is included.

## Docker (container image)

Plain version: the same API, model and checks, packaged as one container image so it runs the same way on any machine with Docker. You provide the secret key when you start it; nothing secret is inside the image.

- Files: `Dockerfile`, `.dockerignore`, `docker_serve.py` (container entrypoint), `docker-compose.yml`, `.env.example`, `verify_docker.py`.
- Base image: `python:3.12.16-slim-bookworm`, pinned by digest. Python 3.12 matches the logged model (3.12.3), so the pickled wrapper loads without MLflow's version warning. Dependencies come from `requirements.lock.txt`.
- The image contains only `app.py`, `docker_serve.py`, `model_metadata.json`, the lock file and `model/`. No `.venv`, `runtime/`, `download_cache/`, evidence, tests, caches or credentials (`.dockerignore` is deny-by-default).
- Runs as non-root user `app` (uid 10001). Binds `0.0.0.0:8000` inside the container; compose publishes it to **`127.0.0.1:8767`** on the host only.
- `API_KEY` is **required at run time**. If it is missing or shorter than 16 characters, the container exits with code 2 and a clear message. It never generates or writes a key file. Compose also refuses to start without `API_KEY`.
- `HEALTHCHECK` calls `GET /health` every 15 s.

```powershell
copy .env.example .env          # edit .env: API_KEY=<long random secret>; .env is git-ignored
docker compose up -d --build    # builds shopsignal-recommendation-api:1.0.0 and starts service 'api'
curl.exe http://127.0.0.1:8767/health
docker compose down             # stop and remove the container (image stays)
```

Without compose: `docker run --rm -e API_KEY -p 127.0.0.1:8767:8000 shopsignal-recommendation-api:1.0.0`. Use `-e API_KEY` with no value so Docker reads it from your shell and the secret stays out of the command line.

**Swap the model without rebuilding:** mount another compatible, trusted MLflow pyfunc directory and point `SHOPSIGNAL_MODEL_PATH` at it. Set `SHOPSIGNAL_METADATA_PATH` to its matching sidecar too. Example: `-v C:/models/other:/models/other:ro -e SHOPSIGNAL_MODEL_PATH=/models/other`. In compose, uncomment the `volumes:` lines and set the variables in `.env`. The same identity and metadata rules as above apply.

Compose hardening: read-only root filesystem, tmpfs for `/app/runtime` and `/tmp`, `no-new-privileges`. A commented `ui:` placeholder shows where a future UI service would go. No UI is included.

**Verified** (`.\.venv\Scripts\python.exe verify_docker.py`; evidence in `evidence/docker_acceptance.json`): 139 checks passed against the real container on 127.0.0.1:8767:
- health, plus 401 for a missing or wrong key on `/model` and `/recommend`;
- 12 invalid-input 422s and the unknown-user 404;
- customer 604577625 returns top product 1004856 (0.8142696619033813), and the container output matches host direct inference;
- all 100 logged sample customers have exact product IDs (max score difference 1.79e-07);
- image and container checks: no `API_KEY` in the image env, history or layers; no Databricks or credential files; non-root user; healthy status; loopback-only publish; key absent from logs;
- a missing key fails clearly, and the test container is removed afterwards.

Image id `sha256:e1121339e056…`, about 140 MB content size (581 MB unpacked). Not done: pushing to any registry, remote or cloud hosting, and UI integration.

Remove the image: `docker image rm shopsignal-recommendation-api:1.0.0`.

## Verify

```powershell
.\.venv\Scripts\python.exe -m pytest test_api.py -q --junitxml=evidence/pytest.xml
.\.venv\Scripts\python.exe verify_live.py
```

- 122 pytest cases passed, including real local model inference and exact IDs for all 100 logged sample customers, auth, input validation, unknown users, startup failure, malicious output fixtures, exclusion-policy default, CORS and docs.
- 125 real HTTP acceptance checks passed against the running localhost server, including all 100 saved samples, actual customer 604577625, API-versus-direct inference and duplicate-port protection.
- The maximum absolute score difference against logged samples was `1.7881393432617188e-07`; all product IDs matched exactly.
- `evidence/pytest.xml`, `evidence/live_acceptance.json`, `checkpoint.json` and `RESUME.md` retain the measured result. Fixture-only failure cases are distinct from the real model checks.

Re-download is optional and needs the existing `dhruvin` OAuth CLI profile: `.\.venv\Scripts\python.exe download_model.py`. It reuses a complete local model and contains a read-only artifact-API fallback. The fallback imports the existing project verification helper; copied standalone packages should use the official downloader with their own authorized profile rather than copy credentials. Never use the source `trial` profile.

`.gitignore` excludes model/cache/venv/runtime files and secrets; include the real model only through a deliberate private artifact handoff, not a public commit. Undo: stop only this service and remove `serving/shopsignal_recommendation_api/` plus its generated LocalAppData runtime directory. No prior project files were changed other than the required external change-log entry.
