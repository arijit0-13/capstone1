# cache.py
import redis, json
r = redis.Redis(host='localhost', port=6379, db=0, decode_responses=True)

def save_memory(session_id, mem_dict, ttl_seconds=24*3600):
    r.setex(f"mem:{session_id}", ttl_seconds, json.dumps(mem_dict))

def load_memory(session_id):
    val = r.get(f"mem:{session_id}")
    if val:
        return json.loads(val)
    return None

def hsave(session_id, dict_obj):
    r.hset(f"memh:{session_id}", mapping=dict_obj)

def hgetall(session_id):
    return r.hgetall(f"memh:{session_id}")
