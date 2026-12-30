"""One place for outgoing HTTP: a User-Agent, strict timeouts and a tiny in-memory cache."""
import threading
import time
from functools import wraps

import requests

HEADERS = {"User-Agent": "DeliveryAI-field-project/1.0 (student project)"}
TIMEOUT = (3.05, 8)   # (connect, read) seconds: a slow outside service can never hang the API


def get_json(url: str, **kwargs):
    """GET and parse JSON. Raises requests exceptions or ValueError on any problem."""
    kwargs.setdefault("timeout", TIMEOUT)
    kwargs.setdefault("headers", HEADERS)
    r = requests.get(url, **kwargs)
    r.raise_for_status()
    return r.json()


def ttl_cache(seconds: int):
    """Cache results for a while. Failures (None) are not cached, so a retry can succeed."""
    def deco(fn):
        store, lock = {}, threading.Lock()

        @wraps(fn)
        def wrapper(*args):
            now = time.monotonic()
            with lock:
                hit = store.get(args)
                if hit and now - hit[0] < seconds:
                    return hit[1]
            value = fn(*args)
            if value is not None:
                with lock:
                    store[args] = (now, value)
            return value

        wrapper.cache_clear = store.clear
        return wrapper
    return deco
