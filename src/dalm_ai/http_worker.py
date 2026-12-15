"""Backend(DALM-Backend) 연동 워커: 내부 API에서 작업을 가져가(claim) 처리하고 결과를 돌려준다.

Backend는 Celery를 쓰지 않고 이 방식으로 AI 워커를 기다린다(DALM-Backend app/ai_validation_worker.py와 같은 계약).

    POST /internal/v1/photo-validations/claim   {"worker_id"} → {"data": {"job": {job_id, photo_id, storage_key,
                                                                image_url, checks, attempt} | null}}
    POST /internal/v1/photo-validations/{id}/result   {status, scores, rejection_code, model_name, model_version,
                                                       processing_time_ms, worker_id}
    POST /internal/v1/photo-embeddings/claim    → {job_id, photo_id, image_url, attempt}
    POST /internal/v1/photo-embeddings/{id}/result    {worker_id, ai_title, ai_title_translations, scene, object_action,
                                                       composition, color, mood, labels, attributes, model_name,
                                                       model_version}
    POST /internal/v1/match-explanations/{id}/result  {worker_id, explanation, explanation_translations, source,
                                                       fallback_reason, llm_model, model_name, model_version}
    POST /internal/v1/postcard-translations/claim → {job_id, postcard_id, content, sender_locale, attempt}
    POST /internal/v1/postcard-translations/{id}/result  {worker_id, source_language, translations, llm_model,
                                                          model_name, model_version}
    POST /internal/v1/<kind>/{id}/failure       {worker_id, error_code, error_message, retryable}
    헤더 X-DALM-Internal-Key

- 사진은 image_url(짧게 유효한 서명 주소)에서 받는다. 워커는 저장소 키를 갖지 않는다.
- AI 장애는 거절 코드로 바꾸지 않고 failure로 올린다. 재시도 횟수·간격·작업 회수는 Backend가 정한다.
- 결과를 보냈는데 409(작업 권한 만료·이미 완료)면 다른 워커가 처리한 것이므로 넘어간다. 결과는 결정적이라 중복 처리돼도 같다.

실행:
    DALM_API_BASE_URL=https://... DALM_INTERNAL_API_KEY=... uv run python -m dalm_ai.http_worker [--once]
"""

import argparse
import logging
import os
import signal
import socket
import time
from collections.abc import Callable

import httpx

from dalm_ai.config import load_config
from dalm_ai.model.image_io import ImageDownloadError, InvalidImage, download_image

log = logging.getLogger("dalm_ai.http_worker")

PATHS = {"validation": "/internal/v1/photo-validations", "embedding": "/internal/v1/photo-embeddings",
         "explanation": "/internal/v1/match-explanations", "translation": "/internal/v1/postcard-translations"}
# 작업마다 내려받을 사진: payload 키 → claim 응답의 주소 필드
IMAGES = {"validation": {"image": "image_url"}, "embedding": {"image": "image_url"},
          "explanation": {"source_image": "source_image_url", "candidate_image": "candidate_image_url"},
          "translation": {}}  # 엽서 번역은 텍스트만
# VLM이 일시적으로 안 될 때(시간 초과·API 오류)는 템플릿을 확정하지 않고 재시도한다
RETRY_FALLBACKS = {"timeout", "error"}


class JobFailed(Exception):
    """result 대신 failure로 보낸다. retryable이면 Backend가 다시 시도한다."""

    def __init__(self, code: str, message: str, retryable: bool):
        super().__init__(message)
        self.code, self.retryable = code, retryable


class RetryLater(JobFailed):
    def __init__(self, code: str, message: str):
        super().__init__(code, message, retryable=True)


class Unsupported(Exception):
    """Backend에 아직 없는 작업 종류(예: 배포 순서상 match-explanations가 먼저 없을 때)."""


class LeaseLost(Exception):
    """결과를 보낼 권한이 없다(409). 다른 워커가 가져갔거나 이미 끝난 작업."""


class BackendClient:
    def __init__(self, base_url: str, internal_key: str | None, worker_id: str, timeout_s: float = 30,
                 transport: httpx.BaseTransport | None = None):
        headers = {"X-DALM-Internal-Key": internal_key} if internal_key else {}
        self.worker_id = worker_id
        self._claimed = False
        self.http = httpx.Client(base_url=base_url.rstrip("/"), headers=headers, timeout=timeout_s,
                                 transport=transport)
        # 사진 다운로드용은 따로: 서명 주소는 S3 등 다른 호스트라 내부 키 헤더를 실어 보내면 안 된다.
        # 상대 주소(로컬 Backend)도 받을 수 있게 base_url만 같게 둔다.
        self.download_http = httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout_s,
                                          follow_redirects=True, transport=transport)

    def claim(self, kind: str) -> dict | None:
        """대기 작업 하나. Backend에 이 작업 종류가 아직 없으면(404) Unsupported."""
        r = self.http.post(f"{PATHS[kind]}/claim", json={"worker_id": self.worker_id})
        if r.status_code in (404, 405):
            raise Unsupported(kind)
        r.raise_for_status()
        job = r.json()["data"]["job"]
        if not self._claimed:
            self._claimed = True
            log.info("Backend claim ready worker_id=%s", self.worker_id)
        return job

    def _post(self, kind: str, job_id: str, what: str, body: dict) -> dict:
        r = self.http.post(f"{PATHS[kind]}/{job_id}/{what}", json={**body, "worker_id": self.worker_id})
        if r.status_code == 409:
            raise LeaseLost(r.text[:300])
        r.raise_for_status()
        return r.json().get("data", {})

    def result(self, kind: str, job_id: str, body: dict) -> dict:
        return self._post(kind, job_id, "result", body)

    def failure(self, kind: str, job_id: str, code: str, message: str, retryable: bool) -> dict:
        return self._post(kind, job_id, "failure", {"error_code": code[:50], "error_message": message[:500],
                                                     "retryable": retryable})

    def close(self):
        self.http.close()
        self.download_http.close()


# ---------------------------------------------------------------- 작업 → 결과 본문

def validation_body(job: dict, images: dict, cfg: dict, impl) -> dict:
    started = time.perf_counter()
    res = impl.validate_photo({"job_id": job["job_id"], "photo_id": job["photo_id"],
                               "storage_key": job.get("storage_key"), "checks": job["checks"],
                               "image": images["image"]}, cfg)
    return {"status": res["status"], "scores": res.get("scores"), "rejection_code": res.get("rejection_code"),
            "model_name": res["model_name"], "model_version": res["model_version"],
            "processing_time_ms": int(res.get("processing_time_ms") or (time.perf_counter() - started) * 1000)}


def embedding_body(job: dict, images: dict, cfg: dict, impl) -> dict:
    res = impl.extract_features({"photo_id": job["photo_id"], "image": images["image"]}, cfg)
    # ai_title_translations: {"en", "ja"} 중 검사를 통과한 것만, 없으면 null(Backend는 한국어 제목을 쓴다)
    return {"ai_title": res.get("ai_title"), "ai_title_translations": res.get("ai_title_translations"),
            **res["vectors"], "labels": res.get("labels", {}),
            "attributes": res.get("attributes", {}),  # Backend 컬럼이 생기기 전까지는 무시된다
            "model_name": res["model_name"], "model_version": res["model_version"]}


def explanation_body(job: dict, images: dict, cfg: dict, impl) -> dict:
    """매칭 확정 쌍의 닮은 이유 문장(VLM). 템플릿으로 끝나도 결과로 보내고(Backend는 source가 VLM일 때만 교체),
    시간 초과·API 오류는 재시도한다."""
    from dalm_ai import explain

    eng = impl.engine(cfg) if cfg.get("mode") == "model" and hasattr(impl, "engine") else None
    res = explain.explain_match({
        "match_id": job["match_id"], "source_photo_id": job["source_photo_id"],
        "candidate_photo_id": job["candidate_photo_id"], **images,
        "explanation": job.get("explanation"), "explanation_factors": job.get("explanation_factors"),
        "source_labels": job.get("source_labels"), "candidate_labels": job.get("candidate_labels"),
    }, cfg, engine=eng)
    if res["fallback_reason"] in RETRY_FALLBACKS:
        raise RetryLater("VLM_UNAVAILABLE", f"VLM {res['fallback_reason']}")
    # explanation_translations는 source가 VLM일 때만 실린다(TEMPLATE이면 null, Backend도 무시)
    return {k: res.get(k) for k in ("explanation", "explanation_translations", "source", "fallback_reason", "llm_model",
                                    "model_name", "model_version")}


def translation_body(job: dict, images: dict, cfg: dict, impl) -> dict:
    """엽서 번역. 엽서 내용은 로그·실패 메시지에 넣지 않는다(dalm_ai.translate)."""
    from dalm_ai import translate

    payload = {"postcard_id": job["postcard_id"], "content": job["content"], "sender_locale": job.get("sender_locale")}
    try:
        res = (translate.translate_postcard(payload, cfg) if cfg.get("mode") == "model"
               else impl.translate_postcard(payload, cfg))
    except translate.TranslateFailure as e:
        raise JobFailed(e.code, str(e), e.retryable) from None
    except Exception as e:  # 예상 못 한 오류도 내용이 섞이지 않게 종류만 보낸다
        log.warning("translation job=%s postcard_id=%s 처리 오류: %s", job["job_id"], job["postcard_id"],
                    type(e).__name__)
        raise JobFailed("AI_PROCESSING_ERROR", type(e).__name__, retryable=True) from None
    return {k: res.get(k) for k in ("source_language", "translations", "llm_model", "model_name", "model_version")}


def ready(kind: str, cfg: dict) -> str | None:
    """이 종류의 작업을 지금 처리할 수 없는 이유(None이면 가능). 처리할 수 없으면 가져가지 않아 작업이 대기로 남는다."""
    if kind == "translation" and cfg.get("mode") == "model":
        from dalm_ai import translate
        return translate.available(cfg)
    return None


BUILDERS = {"validation": validation_body, "embedding": embedding_body, "explanation": explanation_body,
            "translation": translation_body}
DEFAULT_KINDS = ("validation", "embedding", "explanation", "translation")


def process(client: BackendClient, kind: str, job: dict, cfg: dict, impl, download=download_image) -> str:
    """작업 하나를 처리하고 결과 종류를 돌려준다: result | failure | lost."""
    job_id = job["job_id"]
    hcfg = cfg.get("http_worker", {})
    try:
        try:
            images = {key: download(job[field], client=client.download_http,
                                    timeout_s=hcfg.get("download_timeout_s", 20),
                                    max_bytes=hcfg.get("max_image_bytes", 30 * 1024 * 1024))
                      for key, field in IMAGES[kind].items()}
            body = BUILDERS[kind](job, images, cfg, impl)
        except JobFailed as e:
            client.failure(kind, job_id, e.code, str(e), retryable=e.retryable)
            return "failure"
        except ImageDownloadError as e:
            client.failure(kind, job_id, "IMAGE_DOWNLOAD_FAILED", str(e), retryable=True)
            return "failure"
        except InvalidImage as e:
            client.failure(kind, job_id, "INVALID_IMAGE", str(e), retryable=False)
            return "failure"
        except Exception as e:  # 모델 오류는 재시도(같은 사진이 계속 실패하면 Backend가 최대 횟수에서 멈춘다)
            log.exception("%s job=%s 처리 오류", kind, job_id)
            client.failure(kind, job_id, "AI_PROCESSING_ERROR", f"{type(e).__name__}: {e}", retryable=True)
            return "failure"
        data = client.result(kind, job_id, body)
        if kind == "translation":  # 엽서 내용·번역은 남기지 않는다
            log.info("%s job=%s %s → %s %s", kind, job_id, job.get("postcard_id"), body.get("source_language"),
                     sorted(body.get("translations") or {}))
        else:
            log.info("%s job=%s %s → %s %s", kind, job_id, job.get("photo_id") or job.get("match_id"),
                     body.get("status") or body.get("source") or "OK",
                     body.get("rejection_code") or body.get("explanation") or data.get("match_id") or "")
        return "result"
    except LeaseLost as e:
        log.warning("%s job=%s 작업 권한 없음(409), 넘어감: %s", kind, job_id, e)
        return "lost"


_unsupported: set[str] = set()
_not_ready: set[str] = set()


def run_once(client: BackendClient, cfg: dict, impl, kinds=DEFAULT_KINDS,
             *, stopping: Callable[[], bool] | None = None) -> int:
    """종류마다 작업을 하나씩 가져가 처리한다. 처리한 개수를 돌려준다(0이면 대기 작업 없음).
    Backend에 없는 작업 종류는 경고 한 번 남기고 건너뛴다(나머지 작업은 계속)."""
    done = 0
    for kind in kinds:
        if stopping is not None and stopping():
            break
        if kind in _unsupported:
            continue
        reason = ready(kind, cfg)
        if reason:
            if kind not in _not_ready:
                log.warning("%s 작업을 가져가지 않음(%s). 작업은 Backend에 대기로 남는다", kind, reason)
                _not_ready.add(kind)
            continue
        _not_ready.discard(kind)
        try:
            job = client.claim(kind)
        except Unsupported:
            log.warning("Backend에 %s 작업 API가 없어 건너뜀(%s/claim 404)", kind, PATHS[kind])
            _unsupported.add(kind)
            continue
        if job:
            process(client, kind, job, cfg, impl)
            done += 1
    return done


def _impl(cfg: dict):
    if cfg.get("mode") == "model":
        from dalm_ai.model import service as impl
        impl.engine(cfg)  # 백본을 먼저 올려 첫 작업이 로딩 시간을 떠안지 않게
        return impl
    from dalm_ai import stub
    return stub


def main(argv=None):
    ap = argparse.ArgumentParser(description="DALM Backend 내부 API 연동 AI 워커")
    ap.add_argument("--once", action="store_true", help="대기 작업을 한 바퀴만 처리하고 끝낸다")
    args = ap.parse_args(argv)
    logging.basicConfig(level=os.environ.get("DALM_LOG_LEVEL", "INFO"),
                        format="%(asctime)s %(levelname)s %(name)s %(message)s")

    cfg = load_config()
    hcfg = cfg.get("http_worker", {})
    base_url = os.environ.get("DALM_API_BASE_URL")
    if not base_url:
        raise SystemExit("DALM_API_BASE_URL이 필요합니다")
    worker_id = os.environ.get("DALM_WORKER_ID") or f"ai-{socket.gethostname()}-{os.getpid()}"
    client = BackendClient(base_url, os.environ.get("DALM_INTERNAL_API_KEY"), worker_id[:100],
                           timeout_s=hcfg.get("api_timeout_s", 30))
    stopping = False

    def request_stop(*_):
        nonlocal stopping
        stopping = True

    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, request_stop)

    impl = _impl(cfg)
    kinds = tuple(hcfg.get("kinds", DEFAULT_KINDS))
    poll, max_backoff = hcfg.get("poll_s", 2), hcfg.get("max_backoff_s", 60)
    log.info("시작 worker_id=%s mode=%s kinds=%s api=%s", worker_id, cfg.get("mode", "stub"), kinds, base_url)

    backoff = poll
    try:
        while not stopping:
            try:
                done = run_once(client, cfg, impl, kinds, stopping=lambda: stopping)
                backoff = poll
            except httpx.HTTPError as e:  # Backend 장애·네트워크: 점점 길게 기다렸다 다시
                log.warning("Backend 연결 실패: %s (%.0fs 뒤 재시도)", e, backoff)
                done, backoff = 0, min(backoff * 2, max_backoff)
                if not stopping:
                    time.sleep(backoff)
                continue
            if args.once:
                break
            if not done and not stopping:
                time.sleep(poll)
    finally:
        client.close()


if __name__ == "__main__":
    main()
