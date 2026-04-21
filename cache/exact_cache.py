# cache/exact_cache.py
import hashlib
import json
import logging
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import redis
from config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

_redis_client = None

def get_redis():
    global _redis_client
    if _redis_client is None:
        _redis_client = redis.from_url(settings.redis_url)
    return _redis_client

def make_cache_key(url: str, question: str = None) -> str:
    raw = f"{url.strip().lower()}|{(question or '').strip().lower()}"
    return "wikispeak:exact:" + hashlib.sha256(raw.encode()).hexdigest()

def get_cached(url: str, question: str = None) -> dict:
    key = make_cache_key(url, question)
    try:
        value = get_redis().get(key)
        if value:
            logger.info(f"Cache HIT for: {url} | {question}")
            return json.loads(value)
    except Exception as e:
        logger.warning(f"Cache get error: {e}")
    return None

def set_cached(url: str, question: str = None, data: dict = None):
    key = make_cache_key(url, question)
    try:
        get_redis().setex(key, settings.cache_ttl_seconds, json.dumps(data))
        logger.info(f"Cache SET for: {url} | {question}")
    except Exception as e:
        logger.warning(f"Cache set error: {e}")