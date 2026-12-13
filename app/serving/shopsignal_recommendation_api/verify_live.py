"""Read-only real HTTP acceptance; secrets stay in memory and out of evidence."""
from pathlib import Path
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
import mlflow.pyfunc
import numpy as np
import pandas as pd
import requests
from app import ROOT


def main():
    base = os.environ.get('API_BASE_URL','http://127.0.0.1:8766').rstrip('/')
    runtime = Path(os.environ.get('SHOPSIGNAL_RUNTIME_DIR', Path(os.environ.get('LOCALAPPDATA', str(ROOT))) / 'shopsignal_api_runtime'))
    key = os.environ.get('API_KEY') or (runtime/'api_key').read_text(encoding='utf-8')
    headers = {'X-API-Key':key}
    session = requests.Session()
    session.trust_env = False
    results=[]
    def check(name,condition):
        if not condition: raise AssertionError(name)
        results.append(name)
    deadline=time.monotonic()+60
    while True:
        try:
            health=session.get(base+'/health',timeout=3)
            if health.status_code==200: break
        except requests.RequestException:
            pass
        if time.monotonic()>deadline: raise RuntimeError('Service never became ready')
        time.sleep(0.2)
    check('health_ready',health.json()=={'ready':True})
    identity=session.get(base+'/model',headers=headers,timeout=10)
    check('model_identity',identity.status_code==200 and identity.json()['model_id']=='m-2438387700cc46afb50fd76707e4c01e')
    check('model_auth',session.get(base+'/model',timeout=10).status_code==401)
    check('recommend_auth_missing',session.post(base+'/recommend',json={'user_id':604577625},timeout=10).status_code==401)
    check('recommend_auth_wrong',session.post(base+'/recommend',headers={'X-API-Key':'wrong'},json={'user_id':604577625},timeout=10).status_code==401)
    bad=[{'user_id':True},{'user_id':1.25},{'user_id':'604577625'},{'user_id':0},{'user_id':-1},{'user_id':2**63},{'user_id':604577625,'k':True},{'user_id':604577625,'k':0},{'user_id':604577625,'k':21},{'user_id':604577625,'k':2.5},{'user_id':604577625,'k':'10'},{'user_id':604577625,'other':1}]
    for index,body in enumerate(bad):
        check('invalid_input_'+str(index),session.post(base+'/recommend',headers=headers,json=body,timeout=10).status_code==422)
    check('unknown_user_404',session.post(base+'/recommend',headers=headers,json={'user_id':1},timeout=10).status_code==404)
    docs=session.get(base+'/docs',timeout=10)
    check('docs_ready_no_key',docs.status_code==200 and key not in docs.text)
    spec=session.get(base+'/openapi.json',timeout=10)
    check('openapi_contract',spec.status_code==200 and spec.json()['components']['securitySchemes']['APIKeyHeader']['name']=='X-API-Key')
    from app import create_app
    # Direct loading with the same local-only tracing setup as the service.
    import mlflow
    mlflow.set_tracking_uri((ROOT/'runtime/mlruns').as_uri())
    mlflow.set_registry_uri((ROOT/'runtime/mlruns').as_uri())
    mlflow.tracing.disable()
    model=mlflow.pyfunc.load_model(str(ROOT/'model'))
    uid=604577625
    direct=model.predict(pd.DataFrame({'user_id':pd.Series([uid],dtype='int64')}),params={'k':10,'exclude_seen':False})
    response=session.post(base+'/recommend',headers=headers,json={'user_id':uid,'k':10},timeout=20)
    check('known_customer_200',response.status_code==200)
    payload=response.json()
    rows=payload['recommendations']
    check('api_matches_direct_ids',[r['product_id'] for r in rows]==direct.product_id.tolist())
    np.testing.assert_allclose([r['score'] for r in rows],direct.score.to_numpy(),rtol=1e-6,atol=1e-6)
    check('api_matches_direct_scores',True)
    sample=json.loads((ROOT/'evidence/sample_100_users.json').read_text())
    max_difference=0.0
    for i,user in enumerate(sample['user_ids']):
        r=session.post(base+'/recommend',headers=headers,json={'user_id':user,'k':20},timeout=20)
        check('logged_sample_'+str(user),r.status_code==200 and [v['product_id'] for v in r.json()['recommendations']]==sample['product_ids'][i])
        actual=np.array([v['score'] for v in r.json()['recommendations']])
        np.testing.assert_allclose(actual,sample['scores'][i],rtol=1e-5,atol=1e-6)
        max_difference=max(max_difference,float(np.max(np.abs(actual-np.array(sample['scores'][i])))))
    server=json.loads((ROOT/'runtime/server.json').read_text())
    # Duplicate launch must fail before rotating this live server's key.
    before=hashlib.sha256((runtime/'api_key').read_bytes()).hexdigest() if not os.environ.get('API_KEY') else None
    env=os.environ.copy()
    env['SHOPSIGNAL_PORT']=str(server['port'])
    duplicate=subprocess.run([sys.executable,str(ROOT/'serve.py')],cwd=ROOT,env=env,capture_output=True,text=True,timeout=30)
    check('exclusive_port_bind',duplicate.returncode!=0)
    if before:
        check('failed_duplicate_preserves_key',hashlib.sha256((runtime/'api_key').read_bytes()).hexdigest()==before)
    evidence={'status':'passed','checks_passed':len(results),'checks':results,'server':server,
              'model_uri':identity.json()['model_uri'],'run_id':identity.json()['run_id'],
              'customer_demo':payload,'logged_sample_count':len(sample['user_ids']),
              'logged_sample_ids_exact':True,'max_absolute_score_difference':max_difference,
              'score_tolerance':{'rtol':1e-5,'atol':1e-6},'exclude_seen':False,
              'source_hashes':{p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in ROOT.glob('*.py')}}
    (ROOT/'evidence/live_acceptance.json').write_text(json.dumps(evidence,indent=2),encoding='utf-8')
    print(json.dumps({'status':'passed','checks_passed':len(results),'logged_sample_count':len(sample['user_ids']),'max_absolute_score_difference':max_difference,'server':server,'demo_top_product_id':rows[0]['product_id']},indent=2))

if __name__=='__main__':
    main()
