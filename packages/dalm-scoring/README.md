# dalm-scoring

DALM 매칭 후보 점수와 "닮은 이유" 템플릿 문장. AI 워커의 재정렬과 **같은 구현**이고, 표준 라이브러리만 씁니다.
가중치·기준·어휘는 `scoring.json`에 들어 있고 AI 파트가 버전과 함께 관리합니다.

## 설치 (Backend)

```toml
# pyproject.toml dependencies
"dalm-scoring @ git+https://github.com/Team-DALM/DALM-AI@<태그 또는 커밋>#subdirectory=packages/dalm-scoring",
```

## 사용

```python
from dalm_scoring import load_scorer

scorer = load_scorer()  # 프로세스에서 한 번

def features(row):  # photo_embeddings 행
    return {"scene": row.scene_vector, "object_action": row.object_action_vector,
            "composition": row.composition_vector, "color": row.color_vector,
            "mood": row.mood_vector, "labels": row.labels or {}}

ranked = scorer.rank(features(source), [{"photo_id": c.photo_id, **features(c)} for c in candidates])
# [{"photo_id", "final_score", "scores": {scene, object_action, composition, color, mood},
#   "explanation_factors": [2~3개], "explanation": "두 사진 모두 …"}, ...]  final_score 내림차순

for item in ranked:
    if not scorer.is_match(item["final_score"]):   # match_threshold(지금 0.75) 미만이면 매칭하지 않음
        break
    ...  # 확정 시도(차단·만료로 실패하면 다음 후보)

scorer.model_name, scorer.model_version   # matches.model_name / model_version에 저장
```

- `scene` 점수가 하한 미만인 후보, 벡터 차원이 이 버전과 다른 후보(예: mock 8차원)는 결과에서 빠집니다.
- 점수는 0~1, 소수 5자리(`NUMERIC(6,5)`). 같은 입력이면 항상 같은 결과입니다.
- 설명 문장은 두 사진의 공통 라벨만 씁니다. 매칭 확정 후 AI 워커의 VLM 문장으로 바뀔 수 있습니다.
- 50개 후보 기준 수십 ms(순수 파이썬).

## 버전

패키지 버전 = AI 재정렬 모델 버전(`parallel-reranker`). 가중치·기준이 바뀌면 minor, 벡터 공간이 바뀌면(encoder major)
차원·범위가 함께 바뀌므로 Backend도 새 버전으로 올려야 합니다.
