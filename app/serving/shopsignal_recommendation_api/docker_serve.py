"""Container entrypoint for the ShopSignal API.

Differences from serve.py (which stays the Windows loopback launcher):
- binds SHOPSIGNAL_HOST (default 0.0.0.0) inside the container; publish it to the host's 127.0.0.1 only;
- REQUIRES API_KEY from the run-time environment and exits with a clear message if it is missing or short,
  so a container never generates or writes a key file into its filesystem or image;
- writes no runtime/server.json.
The key value is never printed.
"""
import os
import sys

import uvicorn

MIN_KEY_LENGTH = 16


def main():
    key = os.environ.get('API_KEY', '')
    if len(key.strip()) < MIN_KEY_LENGTH:
        print('FATAL: API_KEY is not set (or shorter than %d characters). '
              'Pass it at run time, e.g. via a git-ignored .env file used by docker compose, '
              'or `docker run -e API_KEY ...`. Refusing to start.' % MIN_KEY_LENGTH, file=sys.stderr)
        return 2
    host = os.environ.get('SHOPSIGNAL_HOST', '0.0.0.0')
    port = int(os.environ.get('SHOPSIGNAL_PORT', '8000'))
    if not 1024 <= port <= 65535:
        print('FATAL: SHOPSIGNAL_PORT must be 1024..65535', file=sys.stderr)
        return 2
    from app import create_app  # import after the key check: fail fast without loading MLflow
    app = create_app(api_key=key)
    uvicorn.run(app, host=host, port=port, workers=1, access_log=False, log_level='info')
    return 0


if __name__ == '__main__':
    sys.exit(main())
