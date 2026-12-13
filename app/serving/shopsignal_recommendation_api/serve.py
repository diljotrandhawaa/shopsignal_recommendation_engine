"""Start one loopback-only worker, reserving its port before generating a key."""
import json
import os
from pathlib import Path
import socket
import uvicorn
from app import ROOT, create_app


def main():
    port = int(os.environ.get('SHOPSIGNAL_PORT','8766'))
    if not 1024 <= port <= 65535:
        raise ValueError('SHOPSIGNAL_PORT must be 1024..65535')
    sock = socket.socket(socket.AF_INET,socket.SOCK_STREAM)
    if hasattr(socket,'SO_EXCLUSIVEADDRUSE'):
        sock.setsockopt(socket.SOL_SOCKET,socket.SO_EXCLUSIVEADDRUSE,1)
    try:
        sock.bind(('127.0.0.1',port))
        sock.listen(128)
        app = create_app()
        runtime = ROOT / 'runtime'
        runtime.mkdir(exist_ok=True)
        state = {'pid':os.getpid(),'host':'127.0.0.1','port':port,'docs':f'http://127.0.0.1:{port}/docs'}
        (runtime/'server.json').write_text(json.dumps(state,indent=2))
        server = uvicorn.Server(uvicorn.Config(app,host='127.0.0.1',port=port,workers=1,access_log=False,log_level='info'))
        server.run(sockets=[sock])
    finally:
        sock.close()

if __name__ == '__main__':
    main()
