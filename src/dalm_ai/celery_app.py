"""Celery 앱. 실행: celery -A dalm_ai.celery_app worker -Q ai -l info"""

from celery import Celery

from dalm_ai.config import broker_url, load_config, result_backend

config = load_config()

app = Celery("dalm_ai", broker=broker_url(), backend=result_backend(), include=["dalm_ai.tasks"])
app.conf.update(
    task_serializer="json",
    result_serializer="json",
    accept_content=["json"],
    task_default_queue=config["celery"]["queue"],
    result_expires=config["celery"]["result_expires_s"],
    # 워커가 죽으면 작업을 다시 큐에 넣는다. 결과가 결정적이라 중복 실행돼도 안전.
    task_acks_late=True,
    task_reject_on_worker_lost=True,
    worker_prefetch_multiplier=1,
)
