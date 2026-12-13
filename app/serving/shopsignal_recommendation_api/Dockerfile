# ShopSignal recommendation API (FastAPI + MLflow pyfunc ALS factors). No Spark, no Databricks credentials.
#
# Base: official Python 3.12 slim (Debian bookworm), pinned by tag AND digest.
# Why 3.12: the Trial18 model was logged on Python 3.12.3 and its python_model.pkl is a cloudpickle;
# matching the major.minor version removes MLflow's version-mismatch warning and pickle risk.
# The Windows venv (3.11.9) also works; the container was tested on this exact image (see evidence/docker_acceptance.json).
FROM python:3.12.16-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    SHOPSIGNAL_HOST=0.0.0.0 \
    SHOPSIGNAL_PORT=8000 \
    SHOPSIGNAL_MODEL_PATH=/app/model \
    SHOPSIGNAL_METADATA_PATH=/app/model_metadata.json

WORKDIR /app

# Locked, tested dependency set (same file as the Windows venv).
COPY requirements.lock.txt ./
RUN pip install --no-cache-dir -r requirements.lock.txt

# Non-root runtime user. /app/runtime is the only writable app path (MLflow local tracking dir set by app.py).
RUN groupadd --system --gid 10001 app \
 && useradd --system --uid 10001 --gid app --home-dir /home/app --create-home --shell /usr/sbin/nologin app \
 && mkdir -p /app/runtime && chown app:app /app/runtime

# Application code + model artifact only (see .dockerignore). Read-only for the runtime user.
COPY app.py docker_serve.py model_metadata.json ./
COPY model/ ./model/

USER app
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=60s --retries=3 \
  CMD ["python", "-c", "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:%s/health' % os.environ.get('SHOPSIGNAL_PORT','8000'), timeout=4)"]

# API_KEY must be supplied at run time; docker_serve.py exits non-zero if it is missing.
CMD ["python", "docker_serve.py"]
