"""Minimal server-side client. Do not put API_KEY in browser JavaScript."""
import argparse
import json
import os
import urllib.error
import urllib.request


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--user-id',type=int,default=604577625)
    parser.add_argument('--k',type=int,default=10)
    args=parser.parse_args()
    key=os.environ.get('API_KEY')
    if not key:
        raise SystemExit('Set API_KEY in this server-side process environment; never paste it in source code.')
    base=os.environ.get('API_BASE_URL','http://127.0.0.1:8766').rstrip('/')
    request=urllib.request.Request(base+'/recommend',data=json.dumps({'user_id':args.user_id,'k':args.k}).encode(),headers={'Content-Type':'application/json','X-API-Key':key},method='POST')
    try:
        # Local proxy environment should not intercept service credentials.
        opener=urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(request,timeout=30) as response:
            print(json.dumps(json.load(response),indent=2))
    except urllib.error.HTTPError as exc:
        print(json.dumps({'status':exc.code,'error':exc.read().decode('utf-8')},indent=2))
        raise SystemExit(1) from None

if __name__=='__main__':
    main()
