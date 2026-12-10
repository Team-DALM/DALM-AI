"""ai.explain_match 테스트. Gemini는 가짜 클라이언트로 바꿔 네트워크 없이 돈다."""

import copy
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from dalm_ai import explain
from dalm_ai.config import REPO_ROOT, load_config
from dalm_ai.model.store import MemoryFeatureStore


class FakeClient:
    """client.models.generate_content만 흉내 낸다. reply가 함수면 호출해 예외·지연도 낸다."""

    def __init__(self, reply):
        self.calls = []
        self.models = SimpleNamespace(generate_content=self._gen)
        self.reply = reply

    def _gen(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        out = self.reply() if callable(self.reply) else self.reply
        return SimpleNamespace(text=json.dumps(out, ensure_ascii=False),
                               usage_metadata=SimpleNamespace(prompt_token_count=2500, candidates_token_count=60))


GOOD = {"evidence_a": "창가의 컵", "evidence_b": "창가의 컵", "sentence": "두 사진 모두 비 오는 창가에 컵이 놓여 있어요.",
        "ok_a": True, "ok_b": True}  # 같은 가짜 응답을 문장 생성과 사실 확인이 함께 쓴다


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(load_config(REPO_ROOT / "configs" / "v0.yaml"))
    c["storage"]["root"] = str(tmp_path)
    c["explainer"]["timeout_s"] = 1
    rng = np.random.default_rng(0)
    for name in ("a", "b"):
        Image.fromarray(rng.integers(0, 255, (500, 400, 3), dtype=np.uint8)).save(tmp_path / f"{name}.jpg")
    return c


def payload(**kw):
    p = {"match_id": "m1", "source_photo_id": "a", "candidate_photo_id": "b",
         "source_storage_key": "a.jpg", "candidate_storage_key": "b.jpg",
         "explanation": "두 사진 모두 창가를 담고 있어요.", "explanation_factors": ["scene", "mood"]}
    return {**p, **kw}


def run(cfg, p=None, client=None, cache=None, counter=None):
    return explain.explain_match(p or payload(), cfg, client=client, cache=cache or MemoryFeatureStore(),
                                 counter=counter or explain.MemoryCounter())


def test_vlm_sentence_is_returned_and_cached(cfg):
    client, cache = FakeClient(GOOD), MemoryFeatureStore()
    res = run(cfg, client=client, cache=cache)
    assert res["source"] == "VLM" and res["explanation"] == GOOD["sentence"] and res["fallback_reason"] is None
    assert res["model_name"] == "parallel-explainer" and res["llm_model"] == cfg["explainer"]["model"]
    # 사진 두 장 + 지시문, 시스템 지시와 JSON 스키마를 보낸다
    call = client.calls[0]
    assert len(call["contents"]) == 3 and "장면 " in call["contents"][2]
    assert call["config"].system_instruction and call["config"].response_mime_type == "application/json"
    # 같은 쌍(순서가 바뀌어도)은 다시 부르지 않고 같은 문장
    again = run(cfg, payload(source_photo_id="b", candidate_photo_id="a", source_storage_key="b.jpg",
                             candidate_storage_key="a.jpg"), client=client, cache=cache)
    assert again["explanation"] == GOOD["sentence"] and len(client.calls) == 2  # 생성 + 사실 확인 한 번씩


@pytest.mark.parametrize("sentence", [
    "두 사진 모두 차분한 분위기를 자아내요.",            # 뻔한 표현
    "두 사진 모두 식당에서 찍은 음식이 보입니다.",        # 해요체 아님
    "서로 다른 곳에서 같은 노을을 바라봤어요.",          # v3: 반복되던 시작 문구 금지
    "두 사람의 인연처럼 하늘이 닮았어요.",                # 과한 표현
    "두 사진 모두 " + "아주 " * 20 + "닮았어요.",          # 너무 김
])
def test_invalid_reply_falls_back_to_template(cfg, sentence):
    res = run(cfg, client=FakeClient({**GOOD, "sentence": sentence}))
    assert res["source"] == "TEMPLATE" and res["fallback_reason"] == "invalid"
    assert res["explanation"] == "두 사진 모두 창가를 담고 있어요."


def test_unverified_sentence_falls_back_to_factor_sentence(cfg):
    """운영 사례: 방어회와 인형 사진에 한쪽에만 있는 '생선회'를 공통점처럼 쓴 문장."""
    wrong = {"sentence": "둥근 접시에 담긴 생선회를 두 사람 모두 마주했어요.", "evidence_a": "회", "evidence_b": "회"}
    replies = iter([wrong, {"seen_a": "회 접시", "seen_b": "없음", "ok_a": True, "ok_b": False}])
    client, cache = FakeClient(lambda: next(replies)), MemoryFeatureStore()
    res = run(cfg, payload(explanation_factors=["color", "scene"]), client=client, cache=cache)
    assert res["source"] == "TEMPLATE" and res["fallback_reason"] == "unverified"
    assert res["explanation"] == "두 사진의 색감이 닮았어요."   # 라벨 템플릿도 틀릴 수 있어 요소 문장으로
    # 사실 확인에는 사진 두 장과 그 문장을 보낸다. 틀린 문장은 저장하지 않는다
    assert len(client.calls) == 2 and wrong["sentence"] in client.calls[1]["contents"][2]
    assert len(client.calls[1]["contents"]) == 3 and not cache.get("a|b")


def test_verify_timeout_is_retryable_and_can_be_turned_off(cfg):
    replies = iter([GOOD])

    def gen_then_slow():
        try:
            return next(replies)
        except StopIteration:
            time.sleep(2)
            return GOOD
    cfg["explainer"]["verify"]["timeout_s"] = 1
    assert run(cfg, client=FakeClient(gen_then_slow))["fallback_reason"] == "timeout"  # Worker가 다시 시도

    cfg["explainer"]["verify"]["enabled"] = False
    client = FakeClient({**GOOD, "ok_b": False})
    res = run(cfg, client=client)
    assert res["source"] == "VLM" and len(client.calls) == 1


def test_errors_and_timeouts_fall_back_without_raising(cfg):
    def boom():
        raise RuntimeError("503 UNAVAILABLE")
    assert run(cfg, client=FakeClient(boom))["fallback_reason"] == "error"

    def slow():
        time.sleep(2)
        return GOOD
    t = time.time()
    res = run(cfg, client=FakeClient(slow))
    assert res["fallback_reason"] == "timeout" and time.time() - t < 1.8  # 기다리지 않고 바로 템플릿

    missing = run(cfg, payload(candidate_storage_key="nope.jpg"), client=FakeClient(GOOD))
    assert missing["fallback_reason"] == "error"


def test_disabled_no_key_and_daily_limit(cfg, monkeypatch):
    off = copy.deepcopy(cfg)
    off["explainer"]["enabled"] = False
    client = FakeClient(GOOD)
    assert run(off, client=client)["fallback_reason"] == "disabled" and not client.calls

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    explain._state.pop("client", None)
    assert run(cfg)["fallback_reason"] == "no_api_key"

    cfg["explainer"]["daily_limit"] = 2
    counter = explain.MemoryCounter()
    reasons = [run(cfg, payload(match_id=f"m{i}", candidate_photo_id=f"b{i}"), client=FakeClient(GOOD),
                   counter=counter)["fallback_reason"] for i in range(3)]
    assert reasons == [None, None, "daily_limit"]


def test_template_without_backend_hint(cfg):
    p = payload()
    p.pop("explanation")
    p.pop("explanation_factors")
    off = copy.deepcopy(cfg)
    off["explainer"]["enabled"] = False
    assert run(off, p)["explanation"] == "두 사진이 담은 장면이 닮았어요."
    with pytest.raises(ValueError):
        explain.explain_match({"match_id": "m"}, cfg)


def test_stub_config_never_calls_out():
    cfg = load_config(REPO_ROOT / "configs" / "stub.yaml")
    res = explain.explain_match(payload(), cfg, cache=MemoryFeatureStore(), counter=explain.MemoryCounter())
    assert res["source"] == "TEMPLATE" and res["fallback_reason"] == "disabled"
