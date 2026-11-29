"""Backend 입장에서 스텁 워커를 호출해 본다. 워커와 Redis가 떠 있어야 한다.

    uv run python scripts/smoke_send_task.py
"""

import json
import os

from celery import Celery

broker = os.environ.get("DALM_BROKER_URL", "redis://localhost:6379/0")
backend = os.environ.get("DALM_RESULT_BACKEND", "redis://localhost:6379/1")
client = Celery(broker=broker, backend=backend)  # Backend 쪽 앱이라고 가정(워커 코드 import 없음)


def call(name: str, payload: dict, timeout: float = 10) -> dict:
    return client.send_task(name, args=[payload], queue="ai").get(timeout=timeout)


validate = call("ai.validate_photo", {
    "job_id": "job-1", "photo_id": "photo-a", "storage_key": "users/u1/photos/photo-a.jpg",
    "checks": ["QUALITY", "SCREENSHOT", "TEXT_DOMINANT", "QR_BARCODE",
               "SENSITIVE_INFORMATION", "SAFETY", "ADVERTISEMENT"],
})
print("validate_photo:", json.dumps(validate, ensure_ascii=False))

features = call("ai.extract_features", {"photo_id": "photo-a", "storage_key": "users/u1/photos/photo-a.jpg"})
dims = {k: len(v) for k, v in features["vectors"].items()}
print("extract_features:", features["ai_title"], features["labels"], dims)

rerank = call("ai.rerank_candidates", {"source_photo_id": "photo-a",
                                       "candidate_photo_ids": [f"photo-{i}" for i in range(50)]})
print("rerank_candidates:", len(rerank["candidates"]), "후보")
print(json.dumps(rerank["candidates"][0], ensure_ascii=False, indent=2))
