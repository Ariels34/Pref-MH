'''
Block until the vLLM server is ready, then exit.

Polls /v1/models on the OpenAI-compatible endpoint. Exits 0 when the
server responds with the expected model, exits 1 on timeout.
'''
import argparse
import json
import sys
import time
from urllib import request as urlrequest
from urllib import error as urlerror


def is_ready(base_url: str, expected_model: str, timeout: float) -> bool:
    url = base_url.rstrip('/') + '/models'
    try:
        req = urlrequest.Request(url, headers={'Authorization': 'Bearer EMPTY'})
        with urlrequest.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode('utf-8'))
        ids = [m.get('id', '') for m in payload.get('data', [])]
        return expected_model in ids or any(expected_model in m for m in ids)
    except (urlerror.URLError, urlerror.HTTPError, TimeoutError, json.JSONDecodeError):
        return False


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--base_url', default='http://localhost:8000/v1')
    p.add_argument('--model', default='qwen-judge',
                   help='served-model-name passed to vllm serve')
    p.add_argument('--timeout', type=float, default=1800.0,
                   help='give up after this many seconds (default 30 min)')
    p.add_argument('--interval', type=float, default=10.0,
                   help='poll interval in seconds')
    args = p.parse_args()

    deadline = time.time() + args.timeout
    waited = 0.0
    while time.time() < deadline:
        if is_ready(args.base_url, args.model, timeout=5.0):
            print(f'vLLM ready at {args.base_url} (waited {waited:.0f}s)')
            return 0
        time.sleep(args.interval)
        waited += args.interval
        if int(waited) % 60 == 0:
            print(f'still waiting on {args.base_url} (elapsed {waited:.0f}s)')
    print(f'TIMEOUT after {args.timeout}s waiting for {args.base_url}', file=sys.stderr)
    return 1


if __name__ == '__main__':
    sys.exit(main())
