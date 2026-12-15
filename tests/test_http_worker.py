"""Backend 내부 API 연동 워커. Backend는 httpx MockTransport로 흉내 낸다(DALM-Backend의 claim/result/failure 계약)."""

import copy
import io
import json
import uuid
from types import SimpleNamespace

import httpx
import numpy as np
import pytest
from PIL import Image

from dalm_ai import http_worker as W
from dalm_ai import stub
from dalm_ai.config import REPO_ROOT, load_config
from dalm_ai.model.service import Engine
from dalm_ai.model.store import MemoryFeatureStore

KEY = "internal-test-key"
CHECKS = ["QUALITY", "SCREENSHOT", "TEXT_DOMINANT", "QR_BARCODE", "SENSITIVE_INFORMATION", "SAFETY", "ADVERTISEMENT"]


def jpeg(seed=0) -> bytes:
    rng = np.random.default_rng(seed)
    img = Image.fromarray(rng.integers(0, 255, (50, 40, 3), dtype=np.uint8)).resize((400, 500))
    buf = io.BytesIO()
    img.save(buf, "JPEG")
    return buf.getvalue()


class FakeBackend:
    """대기 작업 목록과 받은 요청을 기록한다. image 응답은 photos[url]로 정한다."""

    def __init__(self, explanations=True):
        self.jobs = {"validation": [], "embedding": [], "explanation": [], "translation": []}
        self.explanations = explanations  # False면 Backend에 match-explanations API가 아직 없는 상태
        self.posts: list[tuple[str, dict, dict]] = []   # (path, body, headers)
        self.downloads: list[dict] = []                  # 다운로드 요청 헤더
        self.photos: dict[str, tuple[int, bytes]] = {}
        self.result_status = 200

    def add(self, kind, url="https://bucket.s3.example.com/p.jpg?sig=1", status=200, body=None):
        job = {"job_id": str(uuid.uuid4()), "photo_id": str(uuid.uuid4()), "image_url": url, "attempt": 1}
        if kind == "validation":
            job.update(storage_key=f"users/u/photos/{job['photo_id']}.jpg", checks=CHECKS)
        self.jobs[kind].append(job)
        self.photos[url] = (status, jpeg() if body is None else body)
        return job

    def add_explanation(self, explanation="두 사진 모두 카페를 담고 있어요."):
        job = {"job_id": str(uuid.uuid4()), "match_id": str(uuid.uuid4()), "source_photo_id": "pa",
               "candidate_photo_id": "pb", "attempt": 1, "explanation": explanation,
               "source_image_url": "https://bucket.s3.example.com/a.jpg?sig=1",
               "candidate_image_url": "https://bucket.s3.example.com/b.jpg?sig=2",
               "source_labels": {"scene": ["cafe"], "objects": ["coffee"], "mood": []},
               "candidate_labels": {"scene": ["cafe"], "objects": ["coffee"], "mood": ["calm"]}}
        self.jobs["explanation"].append(job)
        for url in (job["source_image_url"], job["candidate_image_url"]):
            self.photos[url] = (200, jpeg())
        return job

    def handler(self, req: httpx.Request) -> httpx.Response:
        if req.url.host == "bucket.s3.example.com" or req.url.path.startswith("/photos/"):
            self.downloads.append(dict(req.headers))
            status, body = self.photos[str(req.url) if req.url.host != "api.test" else req.url.path]
            return httpx.Response(status, content=body)
        body = json.loads(req.content)
        self.posts.append((req.url.path, body, dict(req.headers)))
        if req.headers.get("x-dalm-internal-key") != KEY:
            return httpx.Response(401)
        kind = ("validation" if "validations" in req.url.path else
                "explanation" if "match-explanations" in req.url.path else
                "translation" if "postcard-translations" in req.url.path else "embedding")
        if kind == "explanation" and not self.explanations:
            return httpx.Response(404)
        if req.url.path.endswith("/claim"):
            job = self.jobs[kind].pop(0) if self.jobs[kind] else None
            return httpx.Response(200, json={"data": {"job": job}})
        if req.url.path.endswith("/result"):
            return httpx.Response(self.result_status, json={"data": {"match_id": None}})
        return httpx.Response(200, json={"data": {"status": "PENDING"}})

    def last(self, suffix):
        return [b for p, b, _ in self.posts if p.endswith(suffix)][-1]


@pytest.fixture
def backend():
    W._unsupported.clear()
    yield FakeBackend()
    W._unsupported.clear()


def client(backend):
    return W.BackendClient("http://api.test", KEY, "ai-test", transport=httpx.MockTransport(backend.handler))


STUB = load_config(REPO_ROOT / "configs" / "stub.yaml")


def test_validation_and_embedding_results_follow_backend_contract(backend):
    v, e = backend.add("validation"), backend.add("embedding", url="https://bucket.s3.example.com/q.jpg?sig=2")
    c = client(backend)
    assert W.run_once(c, STUB, stub) == 2

    body = backend.last(f"/photo-validations/{v['job_id']}/result")
    assert body["status"] in ("PASSED", "REJECTED") and body["worker_id"] == "ai-test"
    assert {"scores", "rejection_code", "model_name", "model_version", "processing_time_ms"} <= set(body)

    body = backend.last(f"/photo-embeddings/{e['job_id']}/result")
    dims = {k: len(body[k]) for k in ("scene", "object_action", "composition", "color", "mood")}
    assert dims == STUB["encoder"]["dims"]
    assert body["ai_title"] and set(body["labels"]) == {"scene", "objects", "mood"}
    assert "warm_light" in body["attributes"] and body["model_name"] == "parallel-encoder"
    # 스텁 제목은 템플릿이라 번역이 없다: 키는 보내되 null(Backend는 한국어 제목을 쓴다)
    assert "ai_title_translations" in body and body["ai_title_translations"] is None

    # 내부 키는 Backend API에만, 서명 주소(S3)로는 보내지 않는다
    assert all(h.get("x-dalm-internal-key") == KEY for _, _, h in backend.posts)
    assert backend.downloads and all("x-dalm-internal-key" not in h for h in backend.downloads)


def test_stop_during_claim_finishes_job_without_claiming_another(backend):
    job = backend.add("validation")
    embedding = backend.add("embedding")
    stopping = False

    def handler(request):
        nonlocal stopping
        response = backend.handler(request)
        if request.url.path.endswith("/claim"):
            stopping = True
        return response

    with_client = W.BackendClient("http://api.test", KEY, "ai-test", transport=httpx.MockTransport(handler))
    try:
        assert W.run_once(with_client, STUB, stub, stopping=lambda: stopping) == 1
    finally:
        with_client.close()

    assert backend.last(f"/photo-validations/{job['job_id']}/result")["worker_id"] == "ai-test"
    assert backend.jobs["embedding"] == [embedding]


def test_no_jobs(backend):
    assert W.run_once(client(backend), STUB, stub) == 0


@pytest.mark.parametrize("status,body,code,retryable", [
    (403, b"expired", "IMAGE_DOWNLOAD_FAILED", True),     # 만료된 서명 주소 → 새 주소로 재시도
    (503, b"", "IMAGE_DOWNLOAD_FAILED", True),
    (200, b"not an image", "INVALID_IMAGE", False),        # 다시 받아도 같음
    (200, b"", "INVALID_IMAGE", False),
])
def test_download_problems_become_failures(backend, status, body, code, retryable):
    job = backend.add("validation", status=status, body=body)
    W.run_once(client(backend), STUB, stub)
    f = backend.last(f"/photo-validations/{job['job_id']}/failure")
    assert f["error_code"] == code and f["retryable"] is retryable


def test_too_large_photo_is_not_retried(backend):
    job = backend.add("embedding")
    cfg = copy.deepcopy(STUB)
    cfg["http_worker"]["max_image_bytes"] = 100
    W.run_once(client(backend), cfg, stub)
    f = backend.last(f"/photo-embeddings/{job['job_id']}/failure")
    assert f["error_code"] == "INVALID_IMAGE" and f["retryable"] is False


def test_model_error_is_retryable_failure_not_rejection(backend):
    job = backend.add("validation")
    broken = SimpleNamespace(validate_photo=lambda p, c: (_ for _ in ()).throw(RuntimeError("CUDA OOM")))
    W.run_once(client(backend), STUB, broken, kinds=("validation",))
    f = backend.last(f"/photo-validations/{job['job_id']}/failure")
    assert f["error_code"] == "AI_PROCESSING_ERROR" and f["retryable"] is True
    assert not [p for p, _, _ in backend.posts if p.endswith("/result")]


def test_lease_lost_is_skipped(backend):
    backend.add("embedding")
    backend.result_status = 409
    c = client(backend)
    job = c.claim("embedding")
    assert W.process(c, "embedding", job, STUB, stub) == "lost"


def test_relative_image_url_from_local_backend(backend):
    job = backend.add("validation", url="/photos/a.jpg")
    W.run_once(client(backend), STUB, stub)
    assert backend.last(f"/photo-validations/{job['job_id']}/result")["status"]


def test_model_engine_uses_downloaded_photo(backend):
    """모델 모드: 저장소 없이 내려받은 사진으로 검사·추출하고, 같은 사진의 백본 결과를 공유한다."""
    from test_model_unit import FakeBackbones

    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "v0.yaml"))
    cfg["feature_store"]["backend"] = "memory"
    cfg["encoder"].pop("dims", None)
    cfg["validator"].pop("head", None)
    cfg["titler"]["enabled"] = False
    calls = {"n": 0}

    class Counting(FakeBackbones):
        def clip_image(self, img):
            calls["n"] += 1
            return super().clip_image(img)

    eng = Engine(cfg, backbones=Counting(), store=MemoryFeatureStore())
    impl = SimpleNamespace(validate_photo=lambda p, c: eng.validate_photo(p),
                           extract_features=lambda p, c: eng.extract_features(p))
    v = backend.add("validation")
    e = backend.add("embedding")
    e["photo_id"] = v["photo_id"]  # 검사를 통과한 같은 사진의 추출 작업
    W.run_once(client(backend), cfg, impl)
    assert backend.last("/result")["model_name"] == "parallel-encoder"
    assert backend.last(f"/photo-validations/{v['job_id']}/result")["model_name"] == "parallel-validator"
    assert calls["n"] == 1


# ---------------------------------------------------------------- 닮은 이유 문장(match-explanations)

TR = {"en": "You both found coffee cups on a table by the window.", "ja": "窓辺のテーブルのコーヒーカップを、二人とも見つめていました。"}


class FakeGemini:
    def __init__(self, sentence="두 사진 모두 창가 테이블에 커피잔이 놓여 있어요.", fail=None, translations=None):
        self.calls = []
        self.sentence, self.fail, self.translations = sentence, fail, translations or {}
        self.models = SimpleNamespace(generate_content=self._gen)

    def _gen(self, model, contents, config):
        self.calls.append(contents)
        if self.fail:
            raise self.fail
        return SimpleNamespace(text=json.dumps({"evidence_a": "컵", "evidence_b": "컵", "ko": self.sentence,
                                                **self.translations}, ensure_ascii=False), usage_metadata=None)


@pytest.fixture
def vlm(monkeypatch):
    """explain_match가 가짜 Gemini를 쓰게 하고, 상태(캐시·상한)를 테스트마다 비운다."""
    from dalm_ai import explain
    fake = FakeGemini()
    explain._state.clear()
    monkeypatch.setattr(explain, "_client", lambda cfg: fake)
    yield fake
    explain._state.clear()


def explain_cfg():
    cfg = copy.deepcopy(STUB)
    cfg["explainer"]["enabled"] = True
    return cfg


def test_explanation_job_sends_translations_with_vlm_sentence(backend, vlm):
    """모델 설정(지시문 v5, 사실 확인 끔)으로 세 언어를 받아 explanation_translations로 보낸다."""
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "v0.yaml"))
    cfg["mode"], cfg["feature_store"]["backend"] = "stub", "memory"
    cfg["explainer"]["verify"]["enabled"] = False
    vlm.translations = TR
    job = backend.add_explanation()
    W.run_once(client(backend), cfg, stub, kinds=("explanation",))
    body = backend.last(f"/match-explanations/{job['job_id']}/result")
    assert body["source"] == "VLM" and body["explanation"] == vlm.sentence
    assert body["explanation_translations"] == TR


def test_explanation_job_sends_vlm_sentence(backend, vlm):
    job = backend.add_explanation()
    assert W.run_once(client(backend), explain_cfg(), stub, kinds=("explanation",)) == 1
    body = backend.last(f"/match-explanations/{job['job_id']}/result")
    assert body["source"] == "VLM" and body["explanation"] == vlm.sentence and body["fallback_reason"] is None
    assert body["model_name"] == "parallel-explainer" and body["llm_model"]
    assert len(backend.downloads) == 2 and len(vlm.calls[0]) == 3  # 두 사진 + 지시문
    assert "카페" in vlm.calls[0][2]  # Backend가 준 DB 라벨의 공통점이 참고 힌트로 들어간다


def test_explanation_template_result_when_disabled(backend, vlm):
    job = backend.add_explanation()
    W.run_once(client(backend), STUB, stub, kinds=("explanation",))  # 스텁 기본값: 꺼짐
    body = backend.last(f"/match-explanations/{job['job_id']}/result")
    assert body["source"] == "TEMPLATE" and body["fallback_reason"] == "disabled"
    assert body["explanation"] == job["explanation"] and not vlm.calls
    assert "explanation_translations" in body and body["explanation_translations"] is None


def test_explanation_vlm_outage_is_retried(backend, vlm):
    vlm.fail = RuntimeError("503 UNAVAILABLE")
    job = backend.add_explanation()
    W.run_once(client(backend), explain_cfg(), stub, kinds=("explanation",))
    f = backend.last(f"/match-explanations/{job['job_id']}/failure")
    assert f["error_code"] == "VLM_UNAVAILABLE" and f["retryable"] is True
    assert not [p for p, _, _ in backend.posts if p.endswith("/result")]


def test_backend_without_explanation_api_keeps_other_jobs_running(backend):
    backend.explanations = False
    v = backend.add("validation")
    c = client(backend)
    assert W.run_once(c, STUB, stub) == 1  # 검사는 처리, 문장 작업은 404라 건너뜀
    assert backend.last(f"/photo-validations/{v['job_id']}/result")
    n = len(backend.posts)
    W.run_once(c, STUB, stub)
    assert not [p for p, _, _ in backend.posts[n:] if "match-explanations" in p]  # 한 번 404면 다시 묻지 않음


def test_bodies_carry_translations_from_impl():
    """embedding_body·explanation_body가 작업 결과의 번역을 그대로 싣는다(골라 담는 키에 빠지면 Backend에 안 간다)."""
    tr = {"en": "Alley in the Afterglow", "ja": "夕焼けがにじむ路地"}
    impl = SimpleNamespace(extract_features=lambda p, c: {**stub.extract_features(p, c), "ai_title_translations": tr})
    body = W.embedding_body({"photo_id": "p1"}, {"image": None}, STUB, impl)
    assert body["ai_title_translations"] == tr


# ---------------------------------------------------------------- 엽서 번역(postcard-translations)

POSTCARD = "비밀 약속 1234\n너도 이 노을 봤어? ㅋㅋ"


def add_translation(backend, content=POSTCARD, sender_locale="ko"):
    job = {"job_id": str(uuid.uuid4()), "postcard_id": str(uuid.uuid4()), "content": content,
           "sender_locale": sender_locale, "attempt": 1}
    backend.jobs["translation"].append(job)
    return job


def model_translation_cfg():
    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "v0.yaml"))
    cfg["feature_store"]["backend"] = "memory"
    return cfg


def test_translation_job_stub_result_without_downloads(backend, caplog):
    job = add_translation(backend)
    with caplog.at_level("DEBUG"):
        assert W.run_once(client(backend), STUB, stub, kinds=("translation",)) == 1
    body = backend.last(f"/postcard-translations/{job['job_id']}/result")
    assert body["source_language"] == "ko" and set(body["translations"]) == {"en", "ja"}
    assert body["model_name"] == "parallel-translator" and body["worker_id"] == "ai-test"
    assert set(body) == {"worker_id", "source_language", "translations", "llm_model", "model_name", "model_version"}
    assert not backend.downloads                     # 텍스트 작업: 사진을 받지 않는다
    assert "1234" not in caplog.text and "노을" not in caplog.text  # 엽서 내용은 로그에 없다


@pytest.mark.parametrize("code,retryable", [
    ("TRANSLATION_TIMEOUT", True), ("LLM_UNAVAILABLE", True),
    ("INVALID_RESPONSE", False), ("SOURCE_LANGUAGE_UNKNOWN", False), ("DAILY_LIMIT_EXCEEDED", False),
])
def test_translation_failures_follow_retry_rules(backend, monkeypatch, code, retryable):
    from dalm_ai import translate

    def fail(payload, cfg, **_):
        raise translate.TranslateFailure(code, "msg", retryable)
    monkeypatch.setattr(translate, "translate_postcard", fail)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    job = add_translation(backend)
    W.run_once(client(backend), model_translation_cfg(), stub, kinds=("translation",))
    f = backend.last(f"/postcard-translations/{job['job_id']}/failure")
    assert (f["error_code"], f["retryable"]) == (code, retryable)


def test_unexpected_translation_error_hides_content(backend, monkeypatch, caplog):
    from dalm_ai import translate

    def boom(payload, cfg, **_):
        raise ValueError(f"bad {payload['content']}")   # 내용이 들어간 예외 메시지
    monkeypatch.setattr(translate, "translate_postcard", boom)
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    job = add_translation(backend)
    with caplog.at_level("DEBUG"):
        W.run_once(client(backend), model_translation_cfg(), stub, kinds=("translation",))
    f = backend.last(f"/postcard-translations/{job['job_id']}/failure")
    assert (f["error_code"], f["retryable"]) == ("AI_PROCESSING_ERROR", True)
    assert "1234" not in f["error_message"] and "1234" not in caplog.text


def test_translation_not_claimed_without_key(backend, monkeypatch):
    """모델 모드에서 키가 없거나 꺼져 있으면 가져가지 않는다: 작업은 Backend에 대기로 남는다."""
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    W._not_ready.clear()
    add_translation(backend)
    assert W.run_once(client(backend), model_translation_cfg(), stub, kinds=("translation",)) == 0
    assert not [p for p, _, _ in backend.posts if "postcard-translations" in p]
    assert len(backend.jobs["translation"]) == 1
    W._not_ready.clear()


def test_translation_kind_is_default():
    assert "translation" in W.DEFAULT_KINDS
    for name in ("v0.yaml", "stub.yaml"):
        assert "translation" in load_config(REPO_ROOT / "configs" / name)["http_worker"]["kinds"]
