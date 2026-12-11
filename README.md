<picture><source media="(prefers-color-scheme: dark)" srcset="docs/cover-dark.webp" /><img src="docs/cover-light.webp" width="100%" alt="DALM: 닮은 순간을 찾아주는 사진 엽서 앱. 사진 매칭 → 닮은 이유 설명 → 엽서 교환" /></picture>

**DALM 앱의 AI 워커입니다. 사진이 올라오면 검사하고 특징을 뽑아, 서로 닮은 사진을 찾고 왜 닮았는지 설명합니다.**

> 2026.08 ~ · 5인 팀 (가천대 P 프로젝트) · AI 파트

DALM은 서로 다른 사람이 올린 일상 사진에서 닮은 순간을 찾아 엽서로 주고받게 해 주는 모바일 앱입니다. 이 저장소는 그중 AI 파트로, Backend가 맡긴 작업을 받아 사진 적합성 검사, 요소별 특징 추출, 후보 재정렬, 닮은 이유 문장 생성을 처리합니다. 벡터 검색, 후보 필터링, 매칭 확정은 Backend가 맡고, AI 워커끼리는 서로 직접 호출하지 않습니다.

## 주요 기능

| 작업 | 하는 일 |
| :--- | :--- |
| `ai.validate_photo` | 너무 어둡거나 흐린 사진, 스크린샷, 글자 위주 사진, 광고, QR·바코드, 민감 정보, 선정적·폭력적 사진을 걸러 내고 거절 사유 1개를 돌려줍니다. |
| `ai.extract_features` | 사진 1장에서 요소 벡터 5종, 설명용 라벨, AI 순간 제목, 사진 속성(따뜻한 빛 점수)을 만듭니다. |
| `ai.rerank_candidates` | Backend가 찾은 후보를 요소별 점수와 최종 점수로 다시 정렬합니다. 매칭 확정 기준은 지금 0.75입니다. |
| `ai.summarize_moments` | 한 달 동안 올린 사진으로 "나의 시선" 요약(제목, 태그, 자주 찍은 장면·분위기·시간대)을 만듭니다. |
| `ai.explain_match` | 매칭이 확정된 두 사진이 왜 닮았는지 한 문장으로 설명합니다. Gemini가 실패하면 템플릿 문장으로 대신합니다. |

## 기술 스택

| 구분 | 사용 기술 |
| :--- | :--- |
| 언어 | Python 3.11 이상, uv |
| 모델 | PyTorch, Transformers, DreamSim, CLIP, DINOv2, Gemini API |
| 작업 처리 | Backend 내부 API 워커 (httpx), Celery + Redis (AI 단독 점검용) |
| 배포 | Docker, Docker Compose |

## 실행 방법

```bash
uv sync
uv run pytest
```

**워커 실행**

```bash
DALM_API_BASE_URL=http://localhost:8000 uv run python -m dalm_ai.http_worker   # Backend 내부 API 연동 워커
docker compose up -d --build                     # 같은 워커를 Docker로 (스텁)
docker compose --profile celery up -d --build    # Redis + Celery 워커 (AI 단독 점검)
uv run python scripts/smoke_send_task.py         # Celery 작업 5종 호출 점검
```

**모델 v0** (처음 실행할 때 Hugging Face·DreamSim 가중치를 받습니다)

```bash
uv run pytest -m model                               # 실제 백본 테스트
uv run python scripts/make_samples.py                # 샘플 사진 → data/storage/samples
uv run python scripts/inspect_model.py samples       # 검사 점수, 라벨, 지연, 재정렬 확인
DALM_CONFIG=configs/v0.yaml uv run celery -A dalm_ai.celery_app worker -Q ai -l info
```

**평가와 학습** (원본 데이터는 `data/external`, 결과는 `runs/`에 두며 둘 다 커밋하지 않습니다)

```bash
uv run python scripts/fetch_validator_eval.py                    # 검사용 공개 라벨 데이터
uv run python scripts/train_validator_head.py --save weights/validator_head.npz
uv run python scripts/compare_scene.py --tll data/external/tll --device mps   # scene 백본 비교 (TLL)
uv run python scripts/train_reranker.py features --device mps   # TLL 특징
uv run python scripts/train_reranker.py fit                      # 재정렬 가중치
```

Gemini 키는 `.env`의 `GEMINI_API_KEY`에 넣습니다. `.env.example`을 참고하세요.

## 폴더 구조

```text
dalm-ai/
├── src/dalm_ai/
│   ├── http_worker.py      # Backend 내부 API 워커
│   ├── celery_app.py, tasks.py
│   ├── contracts.py        # 작업 입출력 계약
│   ├── explain.py          # 닮은 이유 문장
│   ├── summary.py          # 한 달 요약
│   └── model/              # 백본, 특징, 저장소
├── packages/dalm-scoring/  # Backend와 함께 쓰는 재정렬 점수 패키지 (의존성 없음)
├── configs/                # 모델 설정, 문장 지시문(prompts)
├── scripts/                # 평가, 학습, 내보내기
├── weights/                # 직접 학습한 검사 헤드
├── tests/
└── docs/
```

## 사용한 모델

| 모델 | 용도 | 라이선스 |
| :--- | :--- | :--- |
| [DreamSim](https://github.com/ssundaram21/dreamsim) ensemble | 장면(scene) 벡터 | MIT |
| [CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16) | zero-shot 라벨, 검사 | MIT |
| [DINOv2-small (registers)](https://huggingface.co/facebook/dinov2-with-registers-small) | 구도 주목 지도 | Apache-2.0 |
| [Falconsai NSFW](https://huggingface.co/Falconsai/nsfw_image_detection) | 성적 이미지 검사 | Apache-2.0 |
| Gemini (`gemini-3.5-flash-lite`, API) | 매칭 확정 쌍의 닮은 이유 문장 (`ai.explain_match`) | Google API 약관 |
| `weights/validator_head.npz` (직접 학습) | 스크린샷·텍스트·광고 검사 헤드 (CLIP 임베딩 위 선형 분류기) | — |

평가 데이터의 출처와 라이선스는 `docs/model-v0.md`에 있습니다. 데이터 원본은 저장소에 넣지 않습니다.

## 문서

| 문서 | 내용 |
| :--- | :--- |
| `docs/ai-plan.md` | AI 파트 개발 계획서 |
| `docs/specs/` | 팀 기능 명세, API·인터페이스, DB 스키마, 시스템 구조 |
| `docs/stub-worker.md` | Backend 연동 안내 (내부 API 워커, 작업 5종, 저장 권장 컬럼) |
| `docs/model-v0.md` | 모델 v0 설계, 차원, 보정, 평가 기록 |
| `docs/labels-ko.json` | 라벨 코드 → 한국어 표시 이름 (`scripts/export_labels.py`로 생성) |
| `packages/dalm-scoring/` | Backend용 후보 점수 패키지 (재정렬과 같은 구현) |

## OCI 운영 배포

GitHub Actions는 PR과 `main`에서 잠금 파일 기준 의존성을 설치하고 워커 테스트를 실행합니다. OCI의 `dalm-sydney-worker-deploy.timer`가 같은 커밋의 `main` push CI 성공을 확인한 뒤 운영 워커를 교체합니다.

운영 호스트의 기존 `~/dalm-sydney/worker/.env`, Compose 네트워크 설정, 모델 캐시를 사용합니다. 기존 워커가 작업을 받는 동안 블루·그린 슬롯 중 비활성 슬롯에서 새 워커를 실행합니다. 모델 로드와 백엔드 작업 조회(HTTP 200)를 확인하면 새 슬롯을 활성화하고, 이전 워커에 SIGTERM을 보내 맡은 작업을 마칠 시간을 최대 10분 줍니다. 새 슬롯이 준비되기 전에 실패하면 기존 워커가 계속 작업을 받습니다. 준비에 실패한 커밋은 다음 CI 통과 커밋이 올라올 때까지 건너뜁니다.

타이머는 현재 리비전이 이미 `main`과 같아도 활성 워커를 점검합니다. 컨테이너가 멈추거나, 최근 10분 동안 3번 이상 종료됐거나, 최근 10분 동안 백엔드 작업 조회 성공이 없으면 직전 워커로 롤백을 시도합니다. 공유 백엔드나 터널이 준비되지 않으면 롤백을 미룹니다. 직전 워커를 시작한 뒤 새 작업 조회 성공을 확인해야 활성 슬롯을 되돌리고 문제 워커를 종료합니다. 직전 워커가 준비되지 않으면 기존 활성 슬롯을 유지합니다. 롤백한 커밋은 자동 배포에서 제외합니다.

배포 스크립트는 동시 실행 전에 기존 워커 메모리 사용량과 호스트 여유 메모리를 확인합니다. 모델과 작업량이 바뀌면 실제 동시 구동의 최대 메모리 사용량도 확인해야 합니다. 단일 OCI 호스트 장애 시에는 두 슬롯 모두 영향을 받습니다.

운영에 적용할 때는 CI를 통과한 변경을 반영한 후 호스트에서 새 배포 스크립트를 설치합니다. 기존 타이머는 같은 실행 경로를 사용합니다.

```bash
sudo install -m 0755 deploy/oci/deploy.sh /usr/local/sbin/dalm-sydney-worker-deploy
sudo journalctl -u dalm-sydney-worker-deploy.service -n 50 --no-pager
sudo docker ps --format '{{.Names}} {{.Image}} {{.Status}}'
```

활성 슬롯과 직전 슬롯은 `~/dalm-sydney/deploy-state/active`에서 확인합니다. 첫 전환 전에는 기존 `dalm-sydney-ai-worker-1`이 활성 워커입니다. 운영 환경 설정을 적용하거나 워커를 다시 배포할 때는 배포 스크립트를 통해 관리합니다.
