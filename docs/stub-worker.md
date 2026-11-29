# 스텁 AI 워커 연동 안내 (Backend용)

실제 모델 대신 **계약 형식 그대로의 가짜 응답**을 돌려주는 워커입니다. 응답 형식은 `03_API_및_파트간_인터페이스.pdf` 5~7장과 같고, 10/28 워커 v1로 바꿀 때도 호출 방법은 그대로입니다.

- 결과는 결정적입니다. 같은 `photo_id`(재정렬은 같은 사진 쌍)로 다시 요청하면 같은 값이 나옵니다.
- 현재 `model_version`은 `0.0.0-stub`입니다. 이 값이 저장된 결과는 실제 모델 결과가 아닙니다.

## 아직 합의 전이라 임시로 정한 것

| 항목 | 임시 값 | 설정 위치 |
| --- | --- | --- |
| 작업 이름 | `ai.validate_photo`, `ai.extract_features`, `ai.rerank_candidates` | `configs/stub.yaml` `celery.task_names` |
| 큐 | `ai` | `celery.queue` |
| 결과 전달 | Celery result backend(Redis), Backend가 `AsyncResult.get()`으로 받음 | 환경변수 |
| 직렬화 | JSON, 인자는 계약 JSON dict 하나 | — |
| 벡터 차원 | scene 1792, object_action 61, composition 108, color 72, mood 10 (모델 encoder 1.0.0과 같음) | `encoder.dims` |
| 모델명 접두어 | `parallel-` | `models` |

바꾸고 싶은 게 있으면 알려 주세요. 대부분 설정 파일만 고치면 됩니다.

## 실행

```bash
docker compose up -d --build
```

Redis(6379)와 워커가 함께 뜹니다. Backend가 이미 쓰는 Redis가 있으면 워커만 띄우고 주소를 넘깁니다.

| 환경변수 | 기본값 |
| --- | --- |
| `DALM_BROKER_URL` | `redis://localhost:6379/0` |
| `DALM_RESULT_BACKEND` | `redis://localhost:6379/1` |
| `DALM_CONFIG` | `configs/stub.yaml` |

## Backend에서 호출하는 법

워커 코드를 import할 필요 없이 이름으로 호출합니다.

```python
from celery import Celery

ai = Celery(broker="redis://localhost:6379/0", backend="redis://localhost:6379/1")

result = ai.send_task("ai.validate_photo", args=[{
    "job_id": job_id, "photo_id": photo_id, "storage_key": storage_key,
    "checks": ["QUALITY", "SCREENSHOT", "TEXT_DOMINANT", "QR_BARCODE",
               "SENSITIVE_INFORMATION", "SAFETY", "ADVERTISEMENT"],
}], queue="ai").get(timeout=10)
```

동작 예시는 `scripts/smoke_send_task.py`에 있습니다.

### 작업별 입력

| 작업 | 입력 dict | 응답 |
| --- | --- | --- |
| `ai.validate_photo` | `job_id`, `photo_id`, `storage_key`, `checks` | `PASSED` + `scores`, 또는 `REJECTED` + `rejection_code` 1개 |
| `ai.extract_features` | `photo_id`, `storage_key` | `ai_title`, `vectors` 5종(L2 정규화), `labels` |
| `ai.rerank_candidates` | `source_photo_id`, `candidate_photo_ids` | `final_score` 내림차순 `candidates`. `scene` 하한(0.45) 미만은 빠짐 |

`scores`에는 요청한 `checks`에 해당하는 키만 들어갑니다(`QUALITY` → `quality`, `SAFETY` → `safety`).

## 실패 처리

AI 장애는 **거절 코드로 오지 않습니다.** 작업이 `FAILURE` 상태가 되고 `.get()`이 예외를 던집니다. 이 경우와 타임아웃은 재시도 대상이고, 재시도가 모두 실패하면 `VALIDATION_TEMPORARILY_FAILED`(503)로 처리하면 됩니다. 잘못된 입력(필수 필드 누락, 알 수 없는 검사 항목)도 `ValueError`로 실패합니다.

## 거절·장애 경로 테스트

`configs/stub.yaml`을 고친 뒤 `docker compose restart worker` 하면 됩니다.

```yaml
validate:
  delay_ms: 800        # 로딩 화면 확인용 지연
  reject_ratio: 0.3    # 30% 거절(요청한 checks에 해당하는 코드 중 하나)
  fail_ratio: 0.1      # 10% 장애
  overrides:           # 특정 사진의 결과를 고정
    "<photo_id>": TOO_DARK    # 또는 PASS, FAIL
extract:
  overrides:
    "<photo_id>": FAIL
```

비율은 `photo_id` 해시로 정하기 때문에, 같은 사진은 재시도해도 항상 같은 결과가 나옵니다. 그래서 장애로 걸린 사진으로는 "재시도를 다 써도 실패하는" 경로를 확인할 수 있습니다.
