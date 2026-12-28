import json
from redis_client import get_redis

CHAT_PREFIX="chat:"
MAX_MESSAGES=50
CHAT_TTL_SECONDS=24*60*60

memory_chats:dict[str,list[dict]]={}

def load_messages(session_id:str)->list[dict]:
    try:
        r=get_redis()
        if r:
            return [json.loads(m) for m in r.lrange(CHAT_PREFIX + session_id,0,-1)]
    except Exception as e:
        print(f"[Chatstore] load failed, using in-memory: {e}")
    return list(memory_chats.get(session_id,[]))

def append_message(session_id:str,message:dict):
    try:
        r=get_redis()
        if r:
            key=CHAT_PREFIX + session_id
            pipe=r.pipeline(transaction=False)
            pipe.rpush(key,json.dumps(message,default=str))
            pipe.ltrim(key,-MAX_MESSAGES,-1)
            pipe.expire(key,CHAT_TTL_SECONDS)
            pipe.execute()
            return
    except Exception as e:
        print(f"[Chatstore] append failed, using in-memory: {e}")
    msgs=memory_chats.setdefault(session_id,[])
    msgs.append(message)
    del msgs[:-MAX_MESSAGES]

def clear_messages(session_id: str):
    try:
        r = get_redis()
        if r:
            r.delete(CHAT_PREFIX + session_id)
    except Exception as e:
        print(f"[ChatStore] Clear failed: {e}")
    memory_chats.pop(session_id, None)