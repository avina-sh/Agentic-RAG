import hashlib
import time
import json
import numpy as np
from langchain_core.documents import Document
from database import get_embeddings
from redis_client import get_redis

CACHE_PREFIX="ragcache:"

memory_stats={"exact":0,"semantic":0,"miss":0}

SIMILARITY_THRESHOLD=0.92

memory_store={}
index={}

TTL_BY_SOURCE={
    "kb":None,
    "direct":None,
    "refused":None,
    "web":60*60*3
}

def record(kind:str):
    try:
        r=get_redis()
        if r:
            r.incr(f"{CACHE_PREFIX}{kind}")
        else:
            memory_stats[kind]+1
    except Exception as e:
        print(f"[Cache] stats update failed")

def get_cache_stats() -> dict:
    kinds = ("exact", "semantic", "miss")
    vals = dict(memory_stats)
    try:
        r = get_redis()
        if r:
            vals = {k: int(v or 0) for k, v in zip(kinds, r.mget([f"{CACHE_PREFIX}{k}" for k in kinds]))}
    except Exception as e:
        print(f"[Cache] Stats read failed: {e}")
    hits = vals["exact"] + vals["semantic"]
    total = hits + vals["miss"]
    return {**vals, "hits": hits, "total": total, "hit_rate": hits / total if total else 0.0}

def reset_cache_stats():
    r = get_redis()
    if r:
        for k in ("exact", "semantic", "miss"):
            r.delete(f"{CACHE_PREFIX}{k}")
    for k in memory_stats:
        memory_stats[k] = 0

def exact_cache_key(question:str)->str:
    return CACHE_PREFIX + hashlib.sha256(question.strip().lower().encode()).hexdigest()

def cosine_similarity(a,b):
    a,b=np.array(a),np.array(b)
    return float(np.dot(a,b)/(np.linalg.norm(a) * np.linalg.norm(b)))

def serialize_result(result:dict)->dict:
    return {
        "answer":result.get("answer",""),
        "source_used":result.get("source_used",""),
        "web_sources": result.get("web_sources") or [],
        "kb_docs":[
            {"page_content":d.page_content,"metadata":d.metadata}
            for d in (result.get("kb_docs") or [])
        ],
    }

def deserialize_result(data:dict)->dict:
    return {
        "answer":data["answer"],
        "source_used":data["source_used"],
        "web_sources": data.get("web_sources", []),
        "kb_docs":[
            Document(page_content=d["page_content"],metadata=d["metadata"])
            for d in data["kb_docs"]
        ],
    }

def is_expired(entry)->bool:
    ttl=TTL_BY_SOURCE.get(entry["source_used"])
    if ttl is None:
        return False
    return (time.time() - entry["timestamp"]) > ttl

def refresh_index(r):
    live=set(r.scan_iter(match=CACHE_PREFIX + "*",count=500))
    for k in list(index):
        if k not in live:
            del index[k]
    new=[k for k in live if k not in index]
    if new:
        for k,raw in zip(new,r.mget(new)):
            if not raw:
                continue
            try:
                e=json.loads(raw)
            except ValueError:
                continue
            if isinstance(e,dict) and "embedding" in e:
                index[k]={"embedding":np.array(e["embedding"]),"question":e["question"]}

def best_match(query_embedding, r, min_score):
    if not r:  
        best, best_score = None, 0.0
        for e in iter_entries(None):
            s = cosine_similarity(query_embedding, e["embedding"])
            if s > best_score:
                best, best_score = e, s
        return best_score, best

    refresh_index(r)
    best_key, best_score = None, 0.0
    for k, item in index.items():
        s = cosine_similarity(query_embedding, item["embedding"])
        if s > best_score:
            best_key, best_score = k, s
    if not best_key or best_score < min_score:
        return best_score, None
    raw = r.get(best_key)                      
    return best_score, (json.loads(raw) if raw else None)

def iter_entries(r):
    if r:
        for key in r.scan_iter(match=CACHE_PREFIX + "*"):
            raw = r.get(key)
            if not raw:
                continue
            try:
                entry = json.loads(raw)
            except ValueError:
                continue
            if isinstance(entry, dict) and "embedding" in entry:   
                yield entry
    else:
        for entry in memory_store.values():
            if not is_expired(entry):
                yield entry


def lookup(question:str):
    r=get_redis()
    key=exact_cache_key(question)

    if r:
        raw=r.get(key)
        entry=json.loads(raw) if raw else None
    else:
        entry=memory_store.get(key)
        if entry and is_expired(entry):
            entry=None
    if entry:
        print(f"[Cache] Exact hit: {question}")
        record("exact")
        return deserialize_result(entry["result"])

    query_embedding=get_embeddings().embed_query(question)
    best_score, best_entry = best_match(query_embedding, r, SIMILARITY_THRESHOLD)

    print(f"[Cache] Best semantic score: {best_score:.3f} vs '{best_entry['question'] if best_entry else None}'")

    if best_entry and best_score >= SIMILARITY_THRESHOLD:
        print(f"[Cache] Semantic hit ({best_score:.3f}): '{question}' ~ '{best_entry['question']}'")
        record("semantic")
        return deserialize_result(best_entry["result"])

    record("miss")
    return None


def get_cached_answer(question:str):
    try:
        return lookup(question)
    except Exception as e:
        import traceback 
        traceback.print_exc()
        print(f"[Cache] lookup failed, skipping cache: {e}")
        return None



def store_in_cache(question:str,result:dict):
    try:
        source=result.get("source_used","kb")
        if source=="error":
            return
        entry={
            "question":question,
            "embedding":get_embeddings().embed_query(question),
            "result":serialize_result(result),
            "timestamp":time.time(),
            "source_used":source,
        }
        key=exact_cache_key(question)
        r=get_redis()
        if r:
            r.set(key,json.dumps(entry,default=str),ex=TTL_BY_SOURCE.get(source))
        else:
            memory_store[key]=entry
    except Exception as e:
        print(f"[Cache] Store failed :{e}")

def clear_cache():
    r=get_redis()
    if r:
        for key in r.scan_iter(match=CACHE_PREFIX + "*"):
            r.delete(key)
    memory_store.clear()
    