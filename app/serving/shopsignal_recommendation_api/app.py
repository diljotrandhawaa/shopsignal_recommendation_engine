"""Local factor-inference API. No remote model loading or training."""
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
import json
import logging
import math
import numbers
import os
import secrets
import threading

import mlflow
import mlflow.pyfunc
import pandas as pd
import yaml
from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field

ROOT = Path(__file__).resolve().parent
LOGGER = logging.getLogger('shopsignal_recommendation_api')

class Request(BaseModel):
    model_config = ConfigDict(strict=True, extra='forbid')
    user_id: Annotated[int, Field(gt=0, le=9223372036854775807)]
    k: Annotated[int, Field(ge=1, le=20)] = 10

class Recommendation(BaseModel):
    rank: int
    product_id: int
    score: float

class Response(BaseModel):
    model_id: str
    trial_id: str | None
    user_id: int
    k: int
    recommendations: list[Recommendation]

def checked_rows(result, request):
    """Reject malformed inference; do not silently coerce IDs or scores."""
    columns = {'user_id','rank','product_id','score'}
    if not isinstance(result, pd.DataFrame) or not columns.issubset(result.columns):
        raise ValueError('Invalid output schema')
    if result.empty:
        raise HTTPException(404, 'Unknown user: no learned factor; cold-start fallback is not implemented')
    if len(result) != request.k:
        raise ValueError('Wrong recommendation count')
    records = result.to_dict('records')
    for row in records:
        for field in ('user_id','rank','product_id'):
            if isinstance(row[field], bool) or not isinstance(row[field], numbers.Integral):
                raise ValueError('Noninteger output identifier')
        if row['user_id'] != request.user_id or row['product_id'] <= 0 or row['product_id'] > 9223372036854775807:
            raise ValueError('Invalid output identifier')
        if isinstance(row['score'], bool) or not isinstance(row['score'], numbers.Real) or not math.isfinite(row['score']):
            raise ValueError('Nonfinite output score')
    if [r['rank'] for r in records] != list(range(1, request.k + 1)):
        raise ValueError('Invalid ranks')
    if len({r['product_id'] for r in records}) != request.k:
        raise ValueError('Duplicate recommendations')
    if any(a['score'] < b['score'] for a,b in zip(records,records[1:])):
        raise ValueError('Unsorted scores')
    return [{'rank':int(r['rank']),'product_id':int(r['product_id']),'score':float(r['score'])} for r in records]

def create_app(model_path=None, api_key=None):
    artifact = Path(model_path or os.environ.get('SHOPSIGNAL_MODEL_PATH', ROOT / 'model')).resolve()
    lock = threading.Lock()
    @asynccontextmanager
    async def lifespan(app):
        try:
            descriptor = yaml.safe_load((artifact / 'MLmodel').read_text(encoding='utf-8'))
            model_id = descriptor['model_id']
            metadata_path = Path(os.environ.get('SHOPSIGNAL_METADATA_PATH', ROOT / 'model_metadata.json'))
            metadata = json.loads(metadata_path.read_text(encoding='utf-8')) if metadata_path.exists() else {}
            if metadata.get('model_id') != model_id:
                metadata = {}
            app.state.identity = {
                'model_id':model_id, 'model_uri':'models:/' + model_id,
                'run_id':descriptor.get('run_id'), 'trial_id':metadata.get('trial_id'),
                'exclude_seen':False, 'k_range':[1,20], 'config':metadata.get('config'),
                'evaluation':metadata.get('evaluation'),
            }
            mlflow.set_tracking_uri((ROOT / 'runtime/mlruns').as_uri())
            mlflow.set_registry_uri((ROOT / 'runtime/mlruns').as_uri())
            mlflow.tracing.disable()
            app.state.model = mlflow.pyfunc.load_model(str(artifact))
        except Exception as exc:
            LOGGER.error('Model startup failed (%s); readiness is false', type(exc).__name__)
            app.state.model = None
        try:
            yield
        finally:
            app.state.model = None
    app = FastAPI(title='ShopSignal recommendation API', version='1.0.0', lifespan=lifespan,
                  description='Offline ALS factor inference. IDs and ranking scores only; scores are not probabilities. Random-split metrics are not sales uplift.')
    app.state.model = None
    app.state.identity = None
    key = api_key or os.environ.get('API_KEY') or secrets.token_urlsafe(32)
    if api_key is None and not os.environ.get('API_KEY'):
        runtime = Path(os.environ.get('SHOPSIGNAL_RUNTIME_DIR', Path(os.environ.get('LOCALAPPDATA', str(ROOT))) / 'shopsignal_api_runtime'))
        runtime.mkdir(parents=True, exist_ok=True)
        token_path = runtime / 'api_key'
        token_path.write_text(key, encoding='utf-8')
        try:
            token_path.chmod(0o600)
        except OSError:
            pass
    origins = [x.strip() for x in os.environ.get('SHOPSIGNAL_CORS_ORIGINS','').split(',') if x.strip()]
    if '*' in origins:
        raise ValueError('Wildcard CORS is not allowed')
    if origins:
        app.add_middleware(CORSMiddleware, allow_origins=origins, allow_credentials=False,
                           allow_methods=['GET','POST'], allow_headers=['Content-Type','X-API-Key'])
    header = APIKeyHeader(name='X-API-Key', auto_error=False)
    def authorize(value=Depends(header)):
        if not value or not secrets.compare_digest(value, key):
            raise HTTPException(401, 'Invalid or missing API key')
    def ready():
        if app.state.model is None:
            raise HTTPException(503, 'Model is unavailable')
    @app.get('/health', responses={503:{'description':'Model not ready'}})
    def health():
        ready()
        return {'ready':True}
    @app.get('/model', dependencies=[Depends(authorize)])
    def identity():
        ready()
        return app.state.identity
    @app.post('/recommend', response_model=Response, dependencies=[Depends(authorize)],
              responses={401:{'description':'Missing or invalid X-API-Key'},404:{'description':'Unknown user; no cold-start fallback'},422:{'description':'Invalid strict integer user_id or k'},503:{'description':'Model unavailable'},500:{'description':'Inference or output validation failure'}})
    def recommend(request: Request):
        ready()
        try:
            with lock:
                result = app.state.model.predict(pd.DataFrame({'user_id':pd.Series([request.user_id],dtype='int64')}), params={'k':request.k,'exclude_seen':False})
            rows = checked_rows(result, request)
        except HTTPException:
            raise
        except Exception as exc:
            LOGGER.error('Inference rejected (%s)', type(exc).__name__)
            raise HTTPException(500, 'Recommendation inference failed') from None
        return {'model_id':app.state.identity['model_id'],'trial_id':app.state.identity['trial_id'],
                'user_id':request.user_id,'k':request.k,'recommendations':rows}
    return app

