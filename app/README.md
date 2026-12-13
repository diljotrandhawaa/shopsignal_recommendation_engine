# app – MLflow hand-off, Docker API and UI (Dhruvin Patel)

| Path | What it does |
|---|---|
| `mlflow/README.md` | How models are tracked in MLflow and pulled into the API |
| `serving/shopsignal_recommendation_api/app.py` | FastAPI app: `GET /health`, `GET /model`, `POST /recommend` (X-API-Key auth); loads the MLflow pyfunc model |
| `serving/shopsignal_recommendation_api/docker_serve.py` | Container entrypoint; refuses to start without `API_KEY` |
| `serving/shopsignal_recommendation_api/serve.py` | Windows/venv loopback launcher (port 8766) |
| `serving/shopsignal_recommendation_api/client.py` | Small example client |
| `serving/shopsignal_recommendation_api/download_model.py` | Downloads the MLflow model to `model/` and checks the factor-array SHA-256 |
| `serving/shopsignal_recommendation_api/Dockerfile`, `.dockerignore`, `docker-compose.yml` | Pinned Python 3.12 slim image, non-root, healthcheck, loopback port 8767 |
| `serving/shopsignal_recommendation_api/requirements.txt`, `requirements.lock.txt` | Dependencies (lock file is what the image installs) |
| `serving/shopsignal_recommendation_api/model_metadata.json` | Recipe, run and metric metadata returned by `GET /model` |
| `serving/shopsignal_recommendation_api/.env.example` | Placeholder env file (copy to `.env`, which is git-ignored) |
| `serving/shopsignal_recommendation_api/test_api.py` | pytest suite (needs the downloaded model) |
| `serving/shopsignal_recommendation_api/verify_live.py`, `verify_docker.py` | Live HTTP and Docker acceptance scripts |
| `serving/shopsignal_recommendation_api/evidence/` | Small acceptance summaries and the 100-customer sample used by the tests |
| `serving/shopsignal_recommendation_api/README.md` | Full endpoint contract and run instructions |
| `models/runs/teammate_five_model_comparison/receipts/trial18_reference_arrays_integrity.json` | Expected SHA-256 that `download_model.py` checks (kept at this relative path because the script reads it from `../../models/runs/...`) |
| `ui/` | Streamlit demo UI: customer grid, drag-to-cart shop, checkout, live top-10 from the API and a held-out scorecard. See `ui/README.md` |

The model files (`model/`, ~23 MB `als_arrays.npz`) and the ~140 MB saved Docker image are not in git:
`download_model.py` fetches the model from MLflow, and `docker compose up -d --build` builds the image.

## Run

```
cd app/serving/shopsignal_recommendation_api
python download_model.py            # needs your Databricks CLI profile; see mlflow/README.md
copy .env.example .env              # put a long random API_KEY in .env
docker compose up -d --build        # image shopsignal-recommendation-api:1.0.0 on 127.0.0.1:8767
curl http://127.0.0.1:8767/health
curl -X POST http://127.0.0.1:8767/recommend -H "X-API-Key: <key>" -H "Content-Type: application/json" -d "{\"user_id\": 604577625, \"k\": 10}"
```

Then start the UI: see `ui/README.md` (`streamlit run app.py` in `app/ui`).

Errors: 401 bad/missing key, 404 unknown customer, 422 invalid input, 503 model unavailable.
