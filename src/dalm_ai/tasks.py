"""Backend가 호출하는 Celery 작업 5종. 인자는 계약 JSON dict 하나.

예외는 거절 코드로 바꾸지 않고 그대로 올린다(작업 FAILURE → Backend 재시도).
설정의 mode가 model이면 모델 v0, 아니면 스텁 응답을 쓴다.
"""

from celery.signals import worker_process_init

from dalm_ai import explain, summary
from dalm_ai.celery_app import app, config

if config.get("mode") == "model":
    from dalm_ai.model import service as impl

    @worker_process_init.connect
    def _load_models(**_):
        impl.engine(config)  # 첫 요청이 백본 로딩 시간을 떠안지 않게
else:
    from dalm_ai import stub as impl

names = config["celery"]["task_names"]


@app.task(name=names["validate_photo"])
def validate_photo(payload: dict) -> dict:
    return impl.validate_photo(payload, config)


@app.task(name=names["extract_features"])
def extract_features(payload: dict) -> dict:
    return impl.extract_features(payload, config)


@app.task(name=names["rerank_candidates"])
def rerank_candidates(payload: dict) -> dict:
    return impl.rerank_candidates(payload, config)


@app.task(name=names["summarize_moments"])
def summarize_moments(payload: dict) -> dict:
    """한 달 요약은 라벨 집계라 스텁·모델 모드 모두 같은 구현."""
    return summary.summarize_moments(payload, config)


@app.task(name=names["explain_match"])
def explain_match(payload: dict) -> dict:
    """매칭 확정 쌍의 닮은 이유 문장(VLM). 실패하면 템플릿 문장을 돌려주고 예외를 올리지 않는다."""
    eng = impl.engine(config) if config.get("mode") == "model" else None
    return explain.explain_match(payload, config, engine=eng)
