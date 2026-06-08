from __future__ import annotations

import json
from typing import cast

from redis.asyncio import Redis

from config.settings import Settings, get_settings


def make_redis_client(settings: Settings | None = None) -> Redis:
    resolved_settings = settings or get_settings()
    return cast(Redis, Redis.from_url(resolved_settings.redis_url, decode_responses=True))


class RedisClient:
    def __init__(self, redis: Redis | None = None, settings: Settings | None = None) -> None:
        self._owns_client = redis is None
        self._redis = redis or make_redis_client(settings)

    async def close(self) -> None:
        if self._owns_client:
            await self._redis.aclose()

    async def __aenter__(self) -> RedisClient:
        return self

    async def __aexit__(self, *_args: object) -> None:
        await self.close()

    async def set_job_stage(
        self,
        job_id: str,
        stage: str,
        data: dict,
        ttl: int = 3600,
    ) -> None:
        await self._redis.set(self._job_stage_key(job_id, stage), json.dumps(data), ex=ttl)

    async def get_job_stage(self, job_id: str, stage: str) -> dict | None:
        return self._loads_dict(await self._redis.get(self._job_stage_key(job_id, stage)))

    async def set_claim_cache(
        self,
        cache_key: str,
        nli_result: dict,
        ttl: int = 86400,
    ) -> None:
        await self._redis.set(self._claim_cache_key(cache_key), json.dumps(nli_result), ex=ttl)

    async def get_claim_cache(self, cache_key: str) -> dict | None:
        return self._loads_dict(await self._redis.get(self._claim_cache_key(cache_key)))

    async def incr_rate_limit(self, api_key: str, window_seconds: int = 60) -> int:
        key = f"rate_limit:{api_key}"
        count = int(await self._redis.incr(key))
        if count == 1:
            await self._redis.expire(key, window_seconds)
        return count

    @staticmethod
    def _job_stage_key(job_id: str, stage: str) -> str:
        return f"verification:{job_id}:stage:{stage}"

    @staticmethod
    def _claim_cache_key(cache_key: str) -> str:
        return f"claim_cache:{cache_key}"

    @staticmethod
    def _loads_dict(raw_value: object) -> dict | None:
        if raw_value is None:
            return None
        if isinstance(raw_value, bytes):
            raw_text = raw_value.decode("utf-8")
        else:
            raw_text = str(raw_value)
        try:
            loaded = json.loads(raw_text)
        except json.JSONDecodeError:
            return None
        return loaded if isinstance(loaded, dict) else None


__all__ = ["RedisClient", "make_redis_client"]
