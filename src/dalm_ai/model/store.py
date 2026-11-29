"""추출한 특징 보관소. 재정렬 요청은 후보 ID만 주므로 워커가 자기 추출 결과를 다시 읽는다.

키에 encoder major 버전을 넣어, 벡터 공간이 다른 특징끼리 섞이지 않게 한다.
"""

import json
import os


def _major(version: str) -> str:
    return version.split(".")[0]


class MemoryFeatureStore:
    def __init__(self):
        self._data: dict[str, dict] = {}

    def put(self, photo_id: str, features: dict) -> None:
        self._data[photo_id] = features

    def get(self, photo_id: str) -> dict | None:
        return self._data.get(photo_id)


class RedisFeatureStore:
    def __init__(self, url: str, namespace: str, ttl_s: int, client=None):
        if client is None:
            import redis

            client = redis.Redis.from_url(url)
        self._r = client
        self._ns = namespace
        self._ttl = ttl_s

    def _key(self, photo_id: str) -> str:
        return f"{self._ns}:{photo_id}"

    def put(self, photo_id: str, features: dict) -> None:
        self._r.set(self._key(photo_id), json.dumps(features), ex=self._ttl)

    def get(self, photo_id: str) -> dict | None:
        raw = self._r.get(self._key(photo_id))
        return json.loads(raw) if raw else None


def make_store(cfg: dict):
    fcfg = cfg["feature_store"]
    if fcfg["backend"] == "memory":
        return MemoryFeatureStore()
    enc = cfg["models"]["encoder"]
    url = os.environ.get("DALM_FEATURE_STORE_URL", "redis://localhost:6379/2")
    return RedisFeatureStore(url, f"dalm:features:{enc['name']}:v{_major(enc['version'])}", fcfg["ttl_s"])
