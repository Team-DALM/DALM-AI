"""ai.explain_match 테스트. Gemini는 가짜 클라이언트로 바꿔 네트워크 없이 돈다."""

import copy
import json
import time
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from dalm_ai import explain, i18n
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
        text = out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)  # 문자열이면 그대로(깨진 JSON)
        return SimpleNamespace(text=text,
                               usage_metadata=SimpleNamespace(prompt_token_count=2500, candidates_token_count=60))


TR = {"en": "You both found a cup resting by a rainy window.", "ja": "雨の窓辺に置かれたカップを、二人とも見つめていました。"}
GOOD = {"evidence_a": "창가의 컵", "evidence_b": "창가의 컵", "ko": "두 사진 모두 비 오는 창가에 컵이 놓여 있어요.", **TR,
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
    assert res["source"] == "VLM" and res["explanation"] == GOOD["ko"] and res["fallback_reason"] is None
    assert res["model_name"] == "parallel-explainer" and res["llm_model"] == cfg["explainer"]["model"]
    # 사진 두 장 + 지시문, 시스템 지시와 JSON 스키마를 보낸다
    call = client.calls[0]
    assert len(call["contents"]) == 3 and "장면 " in call["contents"][2]
    assert call["config"].system_instruction and call["config"].response_mime_type == "application/json"
    # 같은 쌍(순서가 바뀌어도)은 다시 부르지 않고 같은 문장
    again = run(cfg, payload(source_photo_id="b", candidate_photo_id="a", source_storage_key="b.jpg",
                             candidate_storage_key="a.jpg"), client=client, cache=cache)
    assert again["explanation"] == GOOD["ko"] and len(client.calls) == 2  # 생성 + 사실 확인 한 번씩


@pytest.mark.parametrize("sentence", [
    "두 사진 모두 차분한 분위기를 자아내요.",            # 뻔한 표현
    "두 사진 모두 식당에서 찍은 음식이 보입니다.",        # 해요체 아님
    "서로 다른 곳에서 같은 노을을 바라봤어요.",          # v3: 반복되던 시작 문구 금지
    "두 사람의 인연처럼 하늘이 닮았어요.",                # 과한 표현
    "두 사진 모두 " + "아주 " * 20 + "닮았어요.",          # 너무 김
])
def test_invalid_reply_falls_back_to_template(cfg, sentence):
    res = run(cfg, client=FakeClient({**GOOD, "ko": sentence}))
    assert res["source"] == "TEMPLATE" and res["fallback_reason"] == "invalid"
    assert res["explanation"] == "두 사진 모두 창가를 담고 있어요."
    assert res["explanation_translations"] is None  # 영어·일본어가 멀쩡해도 템플릿이면 번역 없음


def test_unverified_sentence_falls_back_to_factor_sentence(cfg):
    """운영 사례: 방어회와 인형 사진에 한쪽에만 있는 '생선회'를 공통점처럼 쓴 문장."""
    wrong = {"ko": "둥근 접시에 담긴 생선회를 두 사람 모두 마주했어요.", "evidence_a": "회", "evidence_b": "회", **TR}
    replies = iter([wrong, {"seen_a": "회 접시", "seen_b": "없음", "ok_a": True, "ok_b": False}])
    client, cache = FakeClient(lambda: next(replies)), MemoryFeatureStore()
    res = run(cfg, payload(explanation_factors=["color", "scene"]), client=client, cache=cache)
    assert res["source"] == "TEMPLATE" and res["fallback_reason"] == "unverified"
    assert res["explanation"] == "두 사진의 색감이 닮았어요."   # 라벨 템플릿도 틀릴 수 있어 요소 문장으로
    assert res["explanation_translations"] is None
    # 사실 확인에는 사진 두 장과 그 문장을 보낸다. 틀린 문장은 저장하지 않는다
    assert len(client.calls) == 2 and wrong["ko"] in client.calls[1]["contents"][2]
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


# ---------------------------------------------------------------- 영어·일본어 문장

def test_three_languages_in_one_call_and_cached_together(cfg):
    client, cache = FakeClient(GOOD), MemoryFeatureStore()
    res = run(cfg, client=client, cache=cache)
    assert res["explanation"] == GOOD["ko"] and res["explanation_translations"] == TR
    gen = client.calls[0]["config"]
    assert gen.response_schema["propertyOrdering"][-3:] == ["ko", "en", "ja"]  # 근거 → 한국어 → 영어 → 일본어
    assert gen.max_output_tokens == cfg["explainer"]["max_output_tokens"]
    assert len(client.calls) == 2  # 생성 1번(세 언어) + 사실 확인 1번. 언어별로 따로 부르지 않는다
    # 캐시에서 꺼내도 짝이 맞는 번역이 따라온다
    again = run(cfg, client=client, cache=cache)
    assert again["explanation_translations"] == TR and again["source"] == "VLM" and len(client.calls) == 2
    assert cache.get("a|b") == {"explanation": GOOD["ko"], "translations": TR}


@pytest.mark.parametrize("lang,value", [
    ("en", ""), ("en", "  "),
    ("en", "You both gazed at " + "the soft " * 15 + "light."),               # 120자 초과(자르지 않고 뺀다)
    ("en", "You both saw the sky. It was blue."),                             # 두 문장
    ("en", "It was destiny that you both looked up at the sky."),             # 뻔한 표현
    ("en", "You both looked at the 하늘."),                                    # 한글
    ("en", "you both looked up at the sky"),                                  # 문장 형태 아님
    ("ja", ""), ("ja", "夕暮れに包まれた空を、二人とも見上げていた。"),           # です・ます체 아님
    ("ja", "空を見上げました。二人ともです。"),                                  # 두 문장
    ("ja", "夕暮れに包まれた" + "やわらかな" * 10 + "空を、二人とも見上げていました。"),  # 60자 초과
    ("ja", "하늘を、二人とも見上げていました。"),                                # 한글
    ("ja", "You both looked up."),                                            # 가나·한자 없음
    ("ja", "運命のように、二人とも空を見上げていました。"),                       # 뻔한 표현
])
def test_bad_translation_drops_only_that_language(cfg, lang, value):
    other = "ja" if lang == "en" else "en"
    res = run(cfg, client=FakeClient({**GOOD, lang: value}))
    assert res["source"] == "VLM" and res["explanation"] == GOOD["ko"]
    assert res["explanation_translations"] == {other: TR[other]}


def test_translations_missing_or_all_bad_gives_none(cfg):
    reply = {k: v for k, v in GOOD.items() if k not in ("en", "ja")}
    res = run(cfg, client=FakeClient(reply))
    assert res["source"] == "VLM" and res["explanation_translations"] is None


@pytest.mark.parametrize("reply", [
    '{"evidence_a": "컵", "ko": "두 사진 모두 비 오는 창가에',   # 깨진 JSON(최대 출력 토큰에서 잘림)
    {k: v for k, v in GOOD.items() if k != "ko"},              # 한국어 키 없음
])
def test_broken_or_incomplete_reply_is_template_not_retry(cfg, reply):
    res = run(cfg, client=FakeClient(reply))
    assert res["source"] == "TEMPLATE" and res["fallback_reason"] == "invalid"
    assert res["explanation_translations"] is None


def test_max_tokens_cut_is_invalid(cfg):
    class Cut(FakeClient):
        def _gen(self, model, contents, config):
            r = super()._gen(model, contents, config)
            r.candidates = [SimpleNamespace(finish_reason="FinishReason.MAX_TOKENS")]
            return r
    assert run(cfg, client=Cut(GOOD))["fallback_reason"] == "invalid"


def test_template_paths_never_carry_translations(cfg):
    off = copy.deepcopy(cfg)
    off["explainer"]["enabled"] = False
    assert run(off, client=FakeClient(GOOD))["explanation_translations"] is None
    def boom():
        raise RuntimeError("503")
    assert run(cfg, client=FakeClient(boom))["explanation_translations"] is None


@pytest.mark.parametrize("value", [
    "You both looked up at a sky wrapped in dusk.",
    "Both of you caught the amber light pooling on a white plate.",
    "You both looked out past raindrops clinging to the glass!",
])
def test_valid_sentence_en_accepts(value):
    check = explain._prompt(load_config(REPO_ROOT / "configs" / "v0.yaml"))["check_en"]
    assert i18n.valid_sentence_en(value, check), value


@pytest.mark.parametrize("value", ["夕暮れに包まれた空を、二人とも見上げていました。", "雨粒の残る窓の向こうを、二人とも見つめていました。",
                                   "白いお皿に広がる黄色い光を、二人とも写しました", "窓の縁に落ちる午後の影を、二人とも撮っています。"])
def test_valid_sentence_ja_accepts(value):
    check = explain._prompt(load_config(REPO_ROOT / "configs" / "v0.yaml"))["check_ja"]
    assert i18n.valid_sentence_ja(value, check), value


def test_cache_namespace_separates_prompt_versions(cfg):
    old = copy.deepcopy(cfg)
    old["models"]["explainer"]["version"] = "0.3.0"
    old["explainer"]["prompt"] = "configs/prompts/explain_match_v4.yaml"
    assert explain.cache_namespace(old) == "dalm:explain:parallel-explainer:v0.3:explain_match_v4"
    assert explain.cache_namespace(cfg) == "dalm:explain:parallel-explainer:v0.4:explain_match_v5"


def test_redis_cache_does_not_reuse_old_sentences(cfg):
    """지난 배포가 남긴 v4 문장(번역 없음)을 읽지 않고, 새 문장은 번역과 함께 저장·복원된다."""
    import fakeredis

    from dalm_ai.model.store import RedisFeatureStore
    r = fakeredis.FakeRedis()
    RedisFeatureStore("unused", "dalm:explain:parallel-explainer:v0.3", 60, client=r).put(
        "a|b", {"explanation": "옛 문장이에요."})
    cache = RedisFeatureStore("unused", explain.cache_namespace(cfg), 60, client=r)
    client = FakeClient(GOOD)
    first = run(cfg, client=client, cache=cache)
    assert first["explanation"] == GOOD["ko"] and first["explanation_translations"] == TR
    fresh = RedisFeatureStore("unused", explain.cache_namespace(cfg), 60, client=r)  # 워커 재시작 뒤
    again = run(cfg, client=client, cache=fresh)
    assert again["explanation_translations"] == TR and len(client.calls) == 2


def test_v4_prompt_rollback_still_works(cfg):
    """지시문을 v4로 되돌리면(sentence 키, check_en·check_ja 없음) 한국어만, 번역은 None."""
    cfg["explainer"]["prompt"] = "configs/prompts/explain_match_v4.yaml"
    reply = {**{k: v for k, v in GOOD.items() if k != "ko"}, "sentence": GOOD["ko"]}
    res = run(cfg, client=FakeClient(reply))
    assert res["source"] == "VLM" and res["explanation"] == GOOD["ko"] and res["explanation_translations"] is None


def test_token_log(cfg, caplog):
    with caplog.at_level("INFO", logger="dalm_ai.explain"):
        run(cfg, client=FakeClient(GOOD))
    assert "explain_match match_id=m1 tokens={'in': 2500, 'out': 60}" in caplog.text
