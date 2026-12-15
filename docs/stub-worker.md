# AI 워커 연동 안내 (Backend용)

## Backend 연동: 내부 API 워커 (`python -m dalm_ai.http_worker`)

DALM-Backend의 내부 API 계약(`app/ai_validation_worker.py`, `app/ai_embedding_worker.py`와 같음)에 그대로 붙습니다. Backend의 mock 워커 대신 이 워커를 띄우면 됩니다.

1. `POST /internal/v1/photo-validations/claim`, `/internal/v1/photo-embeddings/claim`, `/internal/v1/match-explanations/claim`으로 작업을 가져갑니다(`X-DALM-Internal-Key`). claim이 404면 Backend에 그 작업이 아직 없는 것으로 보고 그 종류만 건너뜁니다.
2. 작업의 `image_url`(매칭 설명은 `source_image_url`·`candidate_image_url`, 서명 주소)에서 사진을 받습니다. 워커는 저장소 키를 갖지 않고, 내부 키 헤더는 사진 주소로 보내지 않습니다.
3. 결과는 `.../{job_id}/result`, AI 장애는 `.../{job_id}/failure`로 보냅니다. 재시도 횟수·간격은 Backend 설정을 따릅니다.

| 실패 코드 | `retryable` | 상황 |
| --- | --- | --- |
| `IMAGE_DOWNLOAD_FAILED` | true | 서명 주소 만료(403)·네트워크·5xx. 다시 claim하면 새 주소가 나옴 |
| `INVALID_IMAGE` | false | 사진이 아님, 빈 파일, 30MiB 초과 |
| `AI_PROCESSING_ERROR` | true | 모델 오류. 거절 코드로 바꾸지 않음 |
| `VLM_UNAVAILABLE` | true | 매칭 설명: Gemini 시간 초과·오류. 매칭 때 저장한 템플릿 문장은 그대로 |
| `TRANSLATION_TIMEOUT` | true | 엽서 번역: Gemini 시간 초과(6초) |
| `LLM_UNAVAILABLE` | true | 엽서 번역: Gemini API·네트워크 오류(429·5xx 등) |
| `INVALID_RESPONSE` | false | 엽서 번역: 깨진 JSON, 최대 출력 토큰에서 잘린 응답 |
| `SOURCE_LANGUAGE_UNKNOWN` | false | 엽서 번역: 원문 언어를 ko·en·ja 중 하나로 정할 수 없음(이모지뿐인 엽서 등) |
| `DAILY_LIMIT_EXCEEDED` | false | 엽서 번역: 하루 호출 상한(3,000) 초과 |

- 결과를 보냈는데 409(작업 권한 만료·이미 완료)면 넘어갑니다. 결과는 결정적이라 중복 처리돼도 같습니다.
- 임베딩 결과에는 `ai_title`, `ai_title_translations`, 벡터 5종, `labels`와 함께 `attributes`(`warm_light`)가 들어갑니다. 지금 Backend 스키마에는 없어서 무시되고, `PhotoEmbeddingResultRequest`에 `attributes: dict[str, float]`를 추가하면 바로 받을 수 있습니다.
- 벡터 차원: scene 1792, object_action 61, composition 108, color 72, mood 10. 모두 L2 정규화.

### 영어·일본어 문구 (`ai_title_translations`, `explanation_translations`)

`ai_title`·`explanation`은 항상 한국어 원문이고, 영어·일본어는 `*_translations`에 따로 실립니다. Backend가 요청 언어(Accept-Language)에 맞게 고릅니다.

```json
{"ai_title": "노을이 번지는 골목", "ai_title_translations": {"en": "Alley in the Afterglow", "ja": "夕焼けがにじむ路地"}}
{"explanation": "저녁 어스름이 감싼 하늘을 두 사람 모두 바라봤어요.",
 "explanation_translations": {"en": "You both looked up at a sky wrapped in dusk.", "ja": "夕暮れに包まれた空を、二人とも見上げていました。"},
 "source": "VLM"}
```
- 키는 `en`, `ja`만 씁니다. 한국어와 같은 VLM 호출에서 함께 받으므로 제목·문장과 짝이 맞습니다.
- 언어별 형식 검사를 통과한 언어만 넣습니다. 하나도 없으면 `null`이고, 그 언어 화면에는 한국어가 나갑니다.
- 한국어가 템플릿으로 대체되면(`ai_title` 라벨 템플릿, `source: TEMPLATE`) 번역은 항상 `null`입니다.
- 스텁 워커는 `ai_title_translations: null`을 보냅니다.

### 매칭 설명 작업 (`/internal/v1/match-explanations`)

AI 벡터로 매칭이 확정되면 Backend가 같은 트랜잭션에서 작업을 만들고, 워커가 두 사진을 VLM에 보내 닮은 이유 문장을 다시 씁니다.

claim 응답의 `job`:
```json
{"job_id": "uuid", "match_id": "uuid", "source_photo_id": "uuid", "candidate_photo_id": "uuid",
 "source_image_url": "https://...", "candidate_image_url": "https://...",
 "explanation": "매칭 때 저장한 템플릿 문장", "source_labels": {...}, "candidate_labels": {...}, "attempt": 1}
```
result 요청:
```json
{"worker_id": "...", "explanation": "검은 바위에 부서지는 푸른 바다를 둘 다 바라봤어요.",
 "explanation_translations": {"en": "You both watched blue waves breaking on black rocks.", "ja": "黒い岩に砕ける青い波を、二人とも眺めていました。"},
 "source": "VLM", "fallback_reason": null, "llm_model": "gemini-3.5-flash-lite", "model_name": "parallel-explainer",
 "model_version": "0.4.0"}
```
- `source`가 `VLM`일 때만 `matches.explanation`을 바꿉니다. `TEMPLATE`(꺼짐·키 없음·하루 상한·형식 검사 실패)이면 작업만 끝내고 기존 문장을 둡니다.
- Gemini 시간 초과·오류는 result 대신 failure(`VLM_UNAVAILABLE`, 재시도)로 보냅니다.
- 사진이 삭제된 매칭은 Backend가 claim 단계에서 작업을 끝내 외부로 보내지 않습니다.
- `labels`는 워커 특징 저장소에 없을 때(재시작 후) 공통 라벨 힌트로 씁니다.

### 엽서 번역 작업 (`/internal/v1/postcard-translations`)

받는 사람의 언어가 원문과 다를 때 Backend가 작업을 만들고, 워커가 원문 언어를 판정해 나머지 언어로 옮깁니다. 사진이 없는 텍스트 작업이라 내려받기는 없습니다.

claim 응답의 `job`: `{"job_id", "postcard_id", "content", "sender_locale", "attempt"}` (`sender_locale`은 옛 엽서면 `null`)

result 요청:
```json
{"worker_id": "...", "source_language": "ko",
 "translations": {"en": "Did you see this sunset too? I just stood there for ages lol", "ja": "君もこの夕焼け見た？ほんとにしばらく立ち止まっちゃった笑"},
 "llm_model": "gemini-3.5-flash-lite", "model_name": "parallel-translator", "model_version": "0.1.0"}
```
- `translations`에는 원문 언어 키가 없습니다. 언어별 검사(ko 한글 있음, en 한글·가나·한자 없음, ja 한글 없고 가나·한자 있음, 400자 이하)를 통과하지 못했거나 원문과 똑같은 언어는 빠지고, 하나도 없으면 `null`입니다.
- 줄바꿈·이모지는 그대로 옮깁니다. 말투(반말·존댓말)를 살리고, 금지어 검사는 하지 않습니다.
- 엽서 내용은 워커 로그와 실패 메시지(`error_message`)에 넣지 않습니다.
- 모델 모드에서 번역이 꺼져 있거나(`translator.enabled: false`) `GEMINI_API_KEY`가 없으면 번역 작업을 가져가지 않습니다(작업은 대기로 남음). 스텁은 가짜 번역(`[en] 원문`)을 보냅니다.

| 환경변수 | 내용 |
| --- | --- |
| `DALM_API_BASE_URL` | Backend 주소(예: `http://localhost:8000`) |
| `DALM_INTERNAL_API_KEY` | Backend의 같은 이름 값 |
| `DALM_CONFIG` | `configs/stub.yaml`(가짜 결과) 또는 `configs/v0.yaml`(실제 모델) |
| `DALM_WORKER_ID` | 비우면 `ai-<호스트>-<pid>` |
| `DALM_FEATURE_STORE_BACKEND` | `memory`면 Redis 없이 실행 |

```bash
DALM_API_BASE_URL=http://localhost:8000 DALM_INTERNAL_API_KEY=... DALM_CONFIG=configs/v0.yaml \
  uv run --env-file .env python -m dalm_ai.http_worker        # --once: 한 바퀴만
```
Docker로는 `docker compose up -d --build`(스텁), `DALM_WORKER_CONFIG=/app/configs/v0.yaml docker compose up -d --build`(모델).

아래는 Celery로 직접 부르는 작업 5종의 형식입니다. 내부 API 워커도 같은 함수를 쓰므로 결과 형식은 같습니다. `summarize_moments`는 아직 Backend 연동 지점이 없고, `rerank_candidates`는 Backend가 `dalm-scoring` 패키지로 직접 계산합니다.

---

## Celery 작업 (AI 단독 점검용)

AI 워커는 두 모드로 뜹니다. 호출 방법과 응답 형식은 같습니다(`03_API_및_파트간_인터페이스.pdf` 5~7장 + 아래 추가 작업 2종).

- **스텁**(`configs/stub.yaml`, 기본): 모델·사진·외부 호출 없이 **계약 형식 그대로의 가짜 응답**. Flutter·Backend 개발용.
- **모델**(`configs/v0.yaml`): 실제 모델. `explain_match`는 Gemini를 부릅니다.

- 결과는 결정적입니다. 같은 `photo_id`(재정렬은 같은 사진 쌍)로 다시 요청하면 같은 값이 나옵니다.
- 스텁의 `model_version`은 `0.0.0-stub`입니다. 이 값이 저장된 결과는 실제 모델 결과가 아닙니다(`summarize_moments`·`explain_match`는 스텁에서도 실제 구현이라 버전이 같습니다).

## 아직 합의 전이라 임시로 정한 것

| 항목 | 임시 값 | 설정 위치 |
| --- | --- | --- |
| 작업 이름 | `ai.validate_photo`, `ai.extract_features`, `ai.rerank_candidates`, `ai.summarize_moments`, `ai.explain_match` | `celery.task_names` |
| 큐 | `ai` | `celery.queue` |
| 결과 전달 | Celery result backend(Redis), Backend가 `AsyncResult.get()`으로 받음 | 환경변수 |
| 직렬화 | JSON, 인자는 계약 JSON dict 하나 | — |
| 벡터 차원 | scene 1792, object_action 61, composition 108, color 72, mood 10 (모델 encoder 1.2.0과 같음) | `encoder.dims` |
| 모델명 접두어 | `parallel-` | `models` |

바꾸고 싶은 게 있으면 알려 주세요. 대부분 설정 파일만 고치면 됩니다.

## 실행

```bash
docker compose --profile celery up -d --build
```

Redis(6379)와 Celery 워커가 함께 뜹니다(`DALM_WORKER_CONFIG=/app/configs/v0.yaml`을 앞에 붙이면 실제 모델).

다섯 작업을 한 번에 불러 보는 점검 스크립트: `uv run python scripts/smoke_send_task.py` (모델 모드는 `--photos <키1> <키2>`로 실제 사진 키를 넘깁니다).

| 환경변수 | 기본값 |
| --- | --- |
| `DALM_BROKER_URL` | `redis://localhost:6379/0` |
| `DALM_RESULT_BACKEND` | `redis://localhost:6379/1` |
| `DALM_CONFIG` | `configs/stub.yaml` |
| `DALM_FEATURE_STORE_URL` | `redis://localhost:6379/2` (모델 모드 특징 저장소, `explain_match` 문장 보관) |
| `GEMINI_API_KEY` | 없음 → `explain_match`가 템플릿 문장으로 대체 |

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
| `ai.extract_features` | `photo_id`, `storage_key` | `ai_title`, `ai_title_translations`(`en`·`ja` 또는 `null`), `vectors` 5종(L2 정규화), `labels`, `attributes`(`warm_light` 0~1) |
| `ai.rerank_candidates` | `source_photo_id`, `candidate_photo_ids` | `final_score` 내림차순 `candidates`. `scene` 하한 미만은 빠짐. `match_threshold`(매칭 확정 기준, 지금 0.75) |
| `ai.summarize_moments` | `moments`(사진별 `labels`, `attributes` 목록), 선택 `summary_id` | 한 달 요약: `headline`, `title`, `tags`, `top_scenes`·`top_moods`·`top_times`, `warm_light` |
| `ai.explain_match` | `match_id`, `source_photo_id`, `candidate_photo_id`, 두 `storage_key`, 선택 `explanation`·`explanation_factors` | 닮은 이유 한 문장 `explanation`, `explanation_translations`(`en`·`ja`, `TEMPLATE`이면 `null`), `source`(`VLM` 또는 `TEMPLATE`), `fallback_reason` |

## 라벨 한국어 표시

`labels`는 영어 코드(`sky_view`, `calm` 등)입니다. 화면에는 **`docs/labels-ko.json`**의 한국어를 씁니다.
- `ko`: 기본 이름(하늘, 차분한)
- `noun`: 분위기의 이름 형태(차분함). 그래프·목록 이름용
- `tag`: 시간대·날씨의 해시태그 형태(저녁빛, 비)

어휘가 바뀌면 `uv run python scripts/export_labels.py`로 다시 만들고, `encoder_version`이 함께 올라갑니다.

## 사진 속성 `attributes` (encoder 1.1.0부터)

```json
"attributes": {"warm_light": 0.72}
```

- `warm_light`: 사진의 색이 얼마나 따뜻한지 0~1. 회색은 0.5, 노을·조명은 1에 가깝고 푸른 하늘·눈은 0에 가깝습니다.
- 한 달 요약 입력으로 다시 보내야 하므로 `labels`와 함께 저장해 주세요. `labels` JSONB 옆에 `attributes` JSONB 컬럼을 두는 것을 권합니다.

## 한 달 요약 `ai.summarize_moments` ("나의 시선" 화면)

모델 추론 없이 라벨을 세서 만들기 때문에 스텁·모델 모드 모두 실제 결과가 나오고, 같은 입력에는 같은 결과가 나옵니다. 워커의 특징 저장소는 8일이면 지워지므로, **Backend가 저장한 `labels`·`attributes`를 그대로 보내 주세요.**

요청:
```json
{"summary_id": "user-123:2026-08",
 "moments": [{"photo_id": "p1", "labels": {"scene": ["sky_view", "evening"], "objects": [], "mood": ["calm"]},
              "attributes": {"warm_light": 0.81}}, ...]}
```

응답:
```json
{"summary_id": "user-123:2026-08", "status": "OK", "moment_count": 23,
 "headline": "당신은 빛이 머무는 차분한 하늘을 자주 담았어요.",
 "title": "빛이 머무는 차분한 하늘을 자주 바라본 한 달이었어요.",
 "tags": ["저녁빛", "하늘", "창가", "비"],
 "top_scenes": [{"code": "sky_view", "label": "하늘", "count": 8}, {"code": "window_side", "label": "창가", "count": 6}],
 "top_moods": [{"code": "calm", "label": "차분함", "count": 7}],
 "top_times": [{"code": "evening", "label": "저녁", "count": 9}],
 "warm_light": 0.68,
 "model_name": "parallel-summarizer", "model_version": "0.1.0"}
```

- 사진이 3장 미만이면 `status: "NOT_ENOUGH"`, `headline`은 "기록이 쌓이면 나의 시선을 분석해 드려요.", `title`은 `null`, `tags`는 빈 목록입니다(순위·평균은 있는 만큼 채움).
- `warm_light`(평균)를 화면의 "따뜻한 빛 68%"에 씁니다. 사진에 값이 하나도 없으면 `null`입니다.
- "자주 머문 시간", 기록·순간·엽서 개수, 이번 달 사진 목록은 Backend 데이터로 채웁니다. 구도 종류(대각선 등)는 아직 판별 모델이 없어 제공하지 않습니다.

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

## 닮은 이유 문장 `ai.explain_match` (매칭 확정 후)

재정렬 응답의 `explanation`은 템플릿 문장이고 그대로 둡니다. **매칭을 확정한 뒤** 이 작업을 한 번 부르면, 두 사진을 VLM(Gemini)이 보고 쓴 더 구체적인 문장을 돌려줍니다. 앱에는 템플릿 문장을 먼저 보여 주고, 이 응답이 오면 바꾸면 됩니다.

요청:
```json
{"match_id": "uuid", "source_photo_id": "photo-a", "candidate_photo_id": "photo-b",
 "source_storage_key": "users/1/photos/a.jpg", "candidate_storage_key": "users/2/photos/b.jpg",
 "explanation": "두 사진 모두 식당을 담고 있고, 음식도 보여요.", "explanation_factors": ["scene", "object_action"]}
```
`explanation`·`explanation_factors`는 재정렬 응답의 값을 그대로 넘겨 주세요(VLM이 실패했을 때 돌려줄 문장과 참고 힌트). 없으면 워커가 다시 만듭니다.

응답:
```json
{"match_id": "uuid", "source_photo_id": "photo-a", "candidate_photo_id": "photo-b",
 "explanation": "까만 무쇠 철판에 담긴 음식을 두 사람 모두 마주했어요.", "source": "VLM", "fallback_reason": null,
 "llm_model": "gemini-3.5-flash-lite", "model_name": "parallel-explainer", "model_version": "0.2.0"}
```

- **실패해도 작업은 성공으로 끝납니다.** VLM 문장을 못 받으면 `source: "TEMPLATE"`와 넘겨준 템플릿 문장이 옵니다. `fallback_reason`: `disabled`(꺼짐, 스텁 기본값) · `no_api_key` · `daily_limit`(하루 상한) · `timeout`(5초) · `error` · `invalid`(형식 검사 실패, 깨지거나 잘린 JSON 응답). 영어·일본어만 검사에 걸리면 그 언어만 `explanation_translations`에서 빠지고 `source`는 `VLM`입니다.
- `source`가 `TEMPLATE`이면 나중에 다시 불러도 됩니다. `VLM` 문장은 같은 두 사진에 대해 30일 동안 같은 값이 나옵니다.
- 응답은 보통 1.5~2.5초, 한 번 약 1.25원입니다. 매칭 트랜잭션 안에서 기다리지 말고 비동기로 부른 뒤 결과가 오면 저장해 주세요.
- 두 사진이 Google Gemini로 전송됩니다. 개인정보 처리방침에 외부 처리 위탁(Google, 매칭 설명 생성)을 적어야 합니다.

## 저장 권장 (DB 명세 04 기준 추가 컬럼)

AI 응답 중 DB 명세에 아직 자리가 없는 값입니다. 이름은 바꿔도 됩니다.

| 테이블 | 컬럼 | 타입 | 내용 |
| --- | --- | --- | --- |
| `photo_embeddings` | `attributes` | JSONB | `extract_features`의 `attributes`(`warm_light`). 한 달 요약에 다시 보냄 |
| `matches` | `explanation_source` | VARCHAR(10) | `VLM` 또는 `TEMPLATE`. `TEMPLATE`이면 나중에 `explain_match` 재시도 |
| `matches` | `explanation_model_version` | VARCHAR(50) | `explain_match`의 `model_version` |

벡터 컬럼 차원: `scene_vector VECTOR(1792)`, `object_action_vector VECTOR(61)`, `composition_vector VECTOR(108)`, `color_vector VECTOR(72)`, `mood_vector VECTOR(10)`. 모두 L2 정규화되어 있어 코사인 거리(`<=>`, `vector_cosine_ops`)로 검색합니다.

## Backend 구현과 아직 맞출 것 (12/08 DALM-Backend 기준)

1. **재정렬 점수 → `packages/dalm-scoring`**: Backend `app/match_ranking.py`는 원시 코사인에 자체 가중치를 씁니다. 우리 벡터는 무작위 쌍도 코사인이 높아(예: 사물 0.31~0.95) 그 기준이면 거의 다 매칭됩니다. 워커 재정렬과 **같은 구현**을 의존성 없는 패키지로 떼어 냈습니다(후보 50개 약 5ms). Backend는 `dalm-scoring @ git+https://github.com/Team-DALM/DALM-AI@<커밋>#subdirectory=packages/dalm-scoring`을 설치하고, AI 모델 벡터(`model_name`이 `parallel-encoder`)일 때만 `scorer.rank()`·`is_match()`를 쓰면 됩니다(mock 벡터는 기존 계산 유지). 사용법은 `packages/dalm-scoring/README.md`. 가중치·기준을 바꾸면 `scripts/export_scoring.py`로 `scoring.json`을 다시 만들고 패키지 버전 = reranker 버전으로 올립니다.
2. **`attributes`**: `PhotoEmbeddingResultRequest`와 `photo_embeddings`에 `attributes` 추가.
3. **나의 시선**: `summary_text`에 영어 코드가 그대로 들어갑니다(`'sky_view' 장면`). `docs/labels-ko.json`으로 한국어 표시.
4. **닮은 이유 문장**: 워커는 위 `/internal/v1/match-explanations` 계약으로 처리합니다. Backend에 작업 테이블(`match_explanation_jobs`)과 내부 API 3개가 필요합니다.
