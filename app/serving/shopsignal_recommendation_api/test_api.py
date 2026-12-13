from pathlib import Path
from fastapi.testclient import TestClient
import pytest
import pandas as pd
from app import create_app

import json
import numpy as np

HEADERS = {'X-API-Key':'test-only-key'}

@pytest.mark.parametrize('k', [1,5,10,20])
def test_direct_inference_matches_api(client,k):
    uid = 604577625
    direct = client.app.state.model.predict(pd.DataFrame({'user_id':pd.Series([uid],dtype='int64')}),params={'k':k,'exclude_seen':False})
    body = client.post('/recommend',headers=HEADERS,json={'user_id':uid,'k':k}).json()
    assert [r['product_id'] for r in body['recommendations']] == direct.product_id.tolist()
    np.testing.assert_allclose([r['score'] for r in body['recommendations']],direct.score.to_numpy(),rtol=1e-6,atol=1e-6)

@pytest.mark.parametrize('index',range(100))
def test_logged_prediction_sample(client,index):
    sample = json.loads(Path('evidence/sample_100_users.json').read_text())
    uid = sample['user_ids'][index]
    response = client.post('/recommend',headers=HEADERS,json={'user_id':uid,'k':20})
    assert response.status_code == 200
    rows = response.json()['recommendations']
    assert [r['product_id'] for r in rows] == sample['product_ids'][index]
    np.testing.assert_allclose([r['score'] for r in rows],sample['scores'][index],rtol=1e-5,atol=1e-6)

def test_cors_disabled(client):
    result=client.options('/recommend',headers={'Origin':'https://not-authorized.example','Access-Control-Request-Method':'POST'})
    assert 'access-control-allow-origin' not in result.headers

def test_docs_no_embedded_key(client):
    result=client.get('/docs')
    assert result.status_code == 200
    assert 'test-only-key' not in result.text
    spec=client.get('/openapi.json').json()
    assert spec['components']['securitySchemes']['APIKeyHeader']['name'] == 'X-API-Key'


@pytest.fixture(scope='module')
def client():
    with TestClient(create_app(api_key='test-only-key')) as c:
        yield c

def test_identity(client):
    assert client.get('/model').status_code == 401
    body = client.get('/model', headers=HEADERS).json()
    assert body['model_id'] == 'm-2438387700cc46afb50fd76707e4c01e'
    assert body['trial_id'] == 'trial18_reference'
    assert body['evaluation']['split_protocol'] == 'random_event'
    assert body['exclude_seen'] is False
    assert body['config']['event_weights'] == {'view':1.0,'cart':3.0,'purchase':10.0}

def test_failed_startup():
    with TestClient(create_app(model_path=Path('missing-artifact'), api_key='test-only-key')) as c:
        assert c.get('/health').status_code == 503
        response = c.post('/recommend', headers=HEADERS, json={'user_id':604577625})
        assert response.status_code == 503
        assert 'missing-artifact' not in response.text

@pytest.mark.parametrize('kind', ['exception','nan','duplicate','wrong_user','bad_rank','ascending','fractional_product'])
def test_safe_bad_model_output(client, kind):
    class BadModel:
        def predict(self, *args, **kwargs):
            if kind == 'exception':
                raise RuntimeError('secret-marker internal path')
            frame = pd.DataFrame({'user_id':[604577625]*2,'rank':[1,2],'product_id':[100,200],'score':[1.0,0.5]})
            if kind == 'nan': frame.loc[0,'score'] = float('nan')
            if kind == 'duplicate': frame['product_id'] = [100,100]
            if kind == 'wrong_user': frame['user_id'] = [123,123]
            if kind == 'bad_rank': frame['rank'] = [2,3]
            if kind == 'ascending': frame['score'] = [0.5,1.0]
            if kind == 'fractional_product': frame['product_id'] = [100.5,200.5]
            return frame
    original = client.app.state.model
    client.app.state.model = BadModel()
    try:
        response = client.post('/recommend', headers=HEADERS, json={'user_id':604577625,'k':2})
        assert response.status_code == 500
        assert response.json() == {'detail':'Recommendation inference failed'}
        assert 'secret-marker' not in response.text
    finally:
        client.app.state.model = original

def test_launcher_exists():
    assert Path('serve.py').exists(), 'Loopback-only launcher is missing'

def test_wrapper_default_keeps_seen(client):
    uid=604577625
    frame=pd.DataFrame({'user_id':pd.Series([uid],dtype='int64')})
    default=client.app.state.model.predict(frame,params={'k':20})
    explicit=client.app.state.model.predict(frame,params={'k':20,'exclude_seen':False})
    pd.testing.assert_frame_equal(default,explicit)
    underlying=client.app.state.model.unwrap_python_model()
    assert set(default.product_id) & set(underlying._seen(uid))
    filtered=client.app.state.model.predict(frame,params={'k':20,'exclude_seen':True})
    assert not (set(filtered.product_id) & set(underlying._seen(uid)))

def test_no_spark_import(client):
    import sys
    assert not any(x=='pyspark' or x.startswith('pyspark.') for x in sys.modules)

def test_runtime_key(monkeypatch,tmp_path):
    monkeypatch.delenv('API_KEY',raising=False)
    monkeypatch.setenv('SHOPSIGNAL_RUNTIME_DIR',str(tmp_path))
    create_app()
    key=(tmp_path/'api_key').read_text()
    assert len(key)>=32
    create_app()
    assert (tmp_path/'api_key').read_text()!=key

def test_cors_explicit(monkeypatch):
    monkeypatch.setenv('SHOPSIGNAL_CORS_ORIGINS','https://allowed.example')
    with TestClient(create_app(api_key='test-only-key')) as c:
        response=c.options('/recommend',headers={'Origin':'https://allowed.example','Access-Control-Request-Method':'POST','Access-Control-Request-Headers':'X-API-Key'})
        assert response.headers['access-control-allow-origin']=='https://allowed.example'
        denied=c.options('/recommend',headers={'Origin':'https://denied.example','Access-Control-Request-Method':'POST'})
        assert 'access-control-allow-origin' not in denied.headers
    monkeypatch.setenv('SHOPSIGNAL_CORS_ORIGINS','*')
    with pytest.raises(ValueError): create_app(api_key='test-only-key')

def test_model_path_env(monkeypatch):
    monkeypatch.setenv('SHOPSIGNAL_MODEL_PATH','missing-by-config')
    with TestClient(create_app(api_key='test-only-key')) as c:
        assert c.get('/health').status_code==503

def test_real_recommendation():
    assert Path(__file__).with_name('app.py').exists(), 'Recommendation API is not implemented'
    from app import create_app
    with TestClient(create_app(api_key='test-only-key')) as client:
        assert client.get('/health').status_code == 200
        result = client.post('/recommend', headers={'X-API-Key':'test-only-key'}, json={'user_id':604577625,'k':10})
        assert result.status_code == 200
        assert result.json()['recommendations'][0]['product_id'] == 1004856
        assert len(result.json()['recommendations']) == 10
        assert client.post('/recommend', json={'user_id':604577625}).status_code == 401
        for body in [{'user_id':True},{'user_id':1.5},{'user_id':'604577625'},{'user_id':0},{'user_id':2**63},{'user_id':604577625,'k':0},{'user_id':604577625,'k':21},{'user_id':604577625,'k':True},{'user_id':604577625,'extra':'ignored?'}]:
            assert client.post('/recommend', headers={'X-API-Key':'test-only-key'}, json=body).status_code == 422
        assert client.post('/recommend', headers={'X-API-Key':'test-only-key'}, json={'user_id':1}).status_code == 404
