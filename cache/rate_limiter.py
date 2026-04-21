# cache/rate_limiter.py
import logging
import redis
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import get_settings

logger = logging.getLogger(__name__)
settings = get_settings()

_redis_client = None

def get_redis():
    global _redis_client
    if _redis_client is None:
        _redis_client = redis.from_url(settings.redis_url)
    return _redis_client

def is_rate_limited(ip: str) -> bool:
    """
    Returns True if this IP has exceeded the rate limit.
    Uses a sliding 60-second window counter in Redis.
    """
    key = f"wikispeak:ratelimit:{ip}"
    try:
        r = get_redis()
        count = r.incr(key)
        if count == 1:
            r.expire(key, 60)  # start 60s window on first request
        logger.info(f"Rate limit check: {ip} → {count}/{settings.rate_limit_per_minute}")
        return count > settings.rate_limit_per_minute
    except Exception as e:
        logger.warning(f"Rate limit error (allowing request): {e}")
        return False  # fail open — never block if Redis is down