"""Backend 입장에서 AI 워커 작업 5종을 호출해 본다. 워커와 Redis가 떠 있어야 한다.

    docker compose up -d --build
    uv run python scripts/smoke_send_task.py

모델 모드 워커라면 storage_key의 사진이 실제로 있어야 한다(--photos로 키 두 개를 넘긴다).
    uv run python scripts/smoke_send_task.py --photos users/u1/photos/a.jpg users/u2/photos/b.jpg
"""

import argparse
import json
import os
import time

from celery import Celery

ap = argparse.ArgumentParser()
ap.add_argument("--photos", nargs=2, default=["users/u1/photos/photo-a.jpg", "users/u2/photos/photo-b.jpg"])
args = ap.parse_args()

broker = os.environ.get("DALM_BROKER_URL", "redis://localhost:6379/0")
backend = os.environ.get("DALM_RESULT_BACKEND", "redis://localhost:6379/1")
client = Celery(broker=broker, backend=backend)  # Backend 쪽 앱이라고 가정(워커 코드 import 없음)
CHECKS = ["QUALITY", "SCREENSHOT", "TEXT_DOMINANT", "QR_BARCODE", "SENSITIVE_INFORMATION", "SAFETY", "ADVERTISEMENT"]


def call(name: str, payload: dict, timeout: float = 60) -> dict:
    t = time.time()
    out = client.send_task(name, args=[payload], queue="ai").get(timeout=timeout)
    print(f"\n[{name}] {time.time() - t:.2f}s  {out.get('model_name')} {out.get('model_version')}")
    return out


def short(d: dict) -> str:
    return json.dumps(d, ensure_ascii=False)


ids, keys = ["photo-a", "photo-b"], args.photos

for pid, key in zip(ids, keys):
    v = call("ai.validate_photo", {"job_id": f"job-{pid}", "photo_id": pid, "storage_key": key, "checks": CHECKS})
    print(" ", v["status"], v.get("rejection_code") or v.get("scores"))

features = {}
for pid, key in zip(ids, keys):
    f = features[pid] = call("ai.extract_features", {"photo_id": pid, "storage_key": key})
    print(" ", f["ai_title"], short(f["labels"]), short(f.get("attributes", {})))
    print("  dims", {k: len(v) for k, v in f["vectors"].items()})

rerank = call("ai.rerank_candidates", {"source_photo_id": ids[0], "candidate_photo_ids": [ids[1]]})
cand = rerank["candidates"][0] if rerank["candidates"] else None
print(" ", short(cand) if cand else "후보 없음(scene 하한 미만)")

moments = [{"photo_id": pid, "labels": features[pid]["labels"], "attributes": features[pid].get("attributes", {})}
           for pid in ids] * 2  # 요약은 3장 이상이어야 OK
s = call("ai.summarize_moments", {"summary_id": "smoke:2026-12", "moments": moments})
print(" ", s["status"], s["headline"], s["tags"], "warm_light", s["warm_light"])

e = call("ai.explain_match", {
    "match_id": "match-smoke", "source_photo_id": ids[0], "candidate_photo_id": ids[1],
    "source_storage_key": keys[0], "candidate_storage_key": keys[1],
    "explanation": cand["explanation"] if cand else None,
    "explanation_factors": cand["explanation_factors"] if cand else None})
print(" ", e["source"], e["fallback_reason"], e["explanation"])
