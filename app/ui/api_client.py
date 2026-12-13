"""Talks to the ShopSignal recommendation API (the Docker package).

Contract (README_START_HERE.txt in the package):
    POST {RECO_API_URL}            default http://127.0.0.1:8767/recommend
    Header X-API-Key: <API_KEY from the package's private .env>
    Body   {"user_id": <int>, "k": <1..20>}
    200 -> {model_id, trial_id, user_id, k, recommendations: [{rank, product_id, score}]}
    401 bad key, 404 unknown user (no cold-start fallback), 422 bad input, 503 model not ready.

Configure in .streamlit/secrets.toml (or environment variables):
    SHOPSIGNAL_ENV_FILE = "C:/path/to/docker recommendation API/.env"   # key is read from here, never copied
    # or API_KEY = "..."
    # optional: RECO_API_URL = "http://127.0.0.1:8767/recommend"

With no key configured the app runs in MOCK mode with fake, clearly labelled results.
"""
from __future__ import annotations

import hashlib
import os
import random
import time
from pathlib import Path

import requests

DEFAULT_URL = "http://127.0.0.1:8767/recommend"
# In the repo, the API lives next to this folder: app/serving/shopsignal_recommendation_api/.env
REPO_API_ENV = Path(__file__).resolve().parent.parent / "serving" / "shopsignal_recommendation_api" / ".env"


class ApiError(Exception):
    pass


def _setting(name: str, secrets=None):
    if secrets is not None:
        try:
            if name in secrets:
                return str(secrets[name])
        except Exception:  # no secrets.toml present
            pass
    return os.environ.get(name)


def _key_from_env_file(path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("API_KEY="):
            return line[len("API_KEY="):].strip() or None
    return None


class RecoClient:
    def __init__(self, secrets=None):
        self.url = _setting("RECO_API_URL", secrets) or DEFAULT_URL
        self._key = _setting("API_KEY", secrets) or _key_from_env_file(_setting("SHOPSIGNAL_ENV_FILE", secrets) or str(REPO_API_ENV))
        self.timeout = float(_setting("RECO_TIMEOUT_SECONDS", secrets) or 30)
        self.last = None  # last raw call (request, status, ms, response) for the UI

    @property
    def mock(self) -> bool:
        return not self._key

    @property
    def health_url(self) -> str:
        return self.url.rsplit("/", 1)[0] + "/health"

    def health(self) -> bool:
        try:
            return requests.get(self.health_url, timeout=3).json().get("ready") is True
        except Exception:
            return False

    def recommend(self, user_id: int, k: int, session_events: list[dict] | None = None) -> list[dict]:
        """session_events are logged by the UI but not sent: the deployed model returns
        a customer's static top-K from their learned ALS vector."""
        if self.mock:
            return self._mock(user_id, k)
        req = {"user_id": int(user_id), "k": int(k)}
        t0 = time.perf_counter()
        r = requests.post(self.url, headers={"X-API-Key": self._key}, json=req, timeout=self.timeout)
        ms = (time.perf_counter() - t0) * 1000
        if r.status_code == 404:
            raise ApiError(f"Customer {user_id} is not in the trained model (no cold-start fallback).")
        if r.status_code == 401:
            raise ApiError("API key rejected (401). Check SHOPSIGNAL_ENV_FILE / API_KEY.")
        if r.status_code == 503:
            raise ApiError("Model not ready yet (503). Wait for /health to report ready.")
        if r.status_code == 422:
            raise ApiError(f"Invalid request (422): {r.text[:200]}")
        r.raise_for_status()
        body = r.json()
        self.last = {"request": req, "status": r.status_code, "ms": ms, "response": body}
        return [{"rank": x.get("rank"), "product_id": x["product_id"], "score": x.get("score")}
                for x in body.get("recommendations", [])]

    @staticmethod
    def _mock(user_id: int, k: int) -> list[dict]:
        rng = random.Random(int(hashlib.md5(str(user_id).encode()).hexdigest()[:8], 16))
        ids = rng.sample(range(1000000, 1009999), k)
        scores = sorted((round(rng.uniform(0.2, 1.0), 4) for _ in range(k)), reverse=True)
        return [{"rank": i + 1, "product_id": p, "score": s} for i, (p, s) in enumerate(zip(ids, scores))]
