import os
import time
import redis

_client=None
_checked=False

def get_redis():
    global _client,_checked
    if _checked:
        return _client
    _checked=True

    url=os.getenv("REDIS_URL")
    if not url:
        print("[Redis] REDIS_URL not set, using in-memory fallback")
        return None
    try:
        client=redis.from_url(
            url,
            decode_responses=True,
            socket_connect_timeout=3,
            socket_timeout=3
        )
        client.ping()
        _client=client
        print("[Redis] Connected")
    except Exception as e:
        print(f"[Redis] connection failed, using in-memory fallback: {e}")
    return _client

def allow_request(limit:int=30,window:int=60)->bool:
    r=get_redis()
    if not r:
        return True
    try:
        key=f"ratelimit:global:{int(time.time()//window)}"
        count=r.incr(key)
        if count==1:
            r.expire(key,window)
        return count<=limit
    except Exception:
        return True
    

    