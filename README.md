# dalm-ai

DALM 앱의 AI 워커(적합성 검사, 요소별 특징 추출, 후보 재정렬, 설명 생성).

- 계획서: `docs/ai-plan.md`
- 팀 명세: `docs/specs/`
- AI 워커 연동 안내(Backend 내부 API 워커, 작업 5종, 저장 권장 컬럼): `docs/stub-worker.md`
- 모델 v0 설계·차원·보정·평가 기록: `docs/model-v0.md`
- Backend용 후보 점수 패키지(재정렬과 같은 구현, 의존성 없음): `packages/dalm-scoring`
- 라벨 코드 → 한국어 표시 이름: `docs/labels-ko.json` (`scripts/export_labels.py`로 생성)

## 개발

```bash
uv sync
uv run pytest
DALM_API_BASE_URL=http://localhost:8000 uv run python -m dalm_ai.http_worker   # Backend 내부 API 연동 워커
docker compose up -d --build                     # 같은 워커를 Docker로(스텁)
docker compose --profile celery up -d --build    # Redis + Celery 워커(AI 단독 점검)
uv run python scripts/smoke_send_task.py         # Celery 작업 5종 호출 점검

# 모델 v0 (처음 실행 때 Hugging Face·DreamSim 가중치를 내려받는다)
uv run pytest -m model                               # 실제 백본 테스트
uv run python scripts/make_samples.py                # 샘플 사진 → data/storage/samples
uv run python scripts/inspect_model.py samples       # 검사 점수·라벨·지연·재정렬 확인
DALM_CONFIG=configs/v0.yaml uv run celery -A dalm_ai.celery_app worker -Q ai -l info

# 평가·학습 (데이터 원본은 data/external, 결과는 runs/ — 둘 다 커밋하지 않음)
uv run python scripts/fetch_validator_eval.py                    # 검사용 공개 라벨 데이터
uv run python scripts/train_validator_head.py --save weights/validator_head.npz
uv run python scripts/compare_scene.py --tll data/external/tll --device mps   # scene 백본 비교(TLL)
uv run python scripts/train_reranker.py features --device mps   # TLL 특징
uv run python scripts/train_reranker.py fit                      # 재정렬 가중치
```

## 사용한 모델

| 모델 | 용도 | 라이선스 |
| --- | --- | --- |
| [DreamSim](https://github.com/ssundaram21/dreamsim) ensemble | scene 벡터 | MIT |
| [CLIP ViT-B/16](https://huggingface.co/openai/clip-vit-base-patch16) | zero-shot 라벨·검사 | MIT |
| [DINOv2-small (registers)](https://huggingface.co/facebook/dinov2-with-registers-small) | 구도 주목 지도 | Apache-2.0 |
| [Falconsai NSFW](https://huggingface.co/Falconsai/nsfw_image_detection) | 성적 이미지 검사 | Apache-2.0 |
| Gemini (`gemini-3.5-flash-lite`, API) | 매칭 확정 쌍의 닮은 이유 문장(`ai.explain_match`). 키는 `.env`의 `GEMINI_API_KEY` | Google API 약관 |
| `weights/validator_head.npz` (직접 학습) | 스크린샷·텍스트·광고 검사 헤드(CLIP 임베딩 위 선형 분류기) | — |

평가 데이터의 출처와 라이선스는 `docs/model-v0.md`에 있습니다. 데이터 원본은 저장소에 넣지 않습니다.
