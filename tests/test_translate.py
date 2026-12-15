"""엽서 번역 테스트. Gemini는 가짜 클라이언트로 바꿔 네트워크 없이 돈다."""

import copy
import json
import logging
import time
from types import SimpleNamespace

import pytest

from dalm_ai import i18n, stub, translate
from dalm_ai.config import REPO_ROOT, load_config
from dalm_ai.explain import MemoryCounter

CONTENT = "너도 이 노을 봤어?\n나 진짜 한참 서 있었어 ㅋㅋ 🌅"
GOOD = {"source_language": "ko", "ko": CONTENT,
        "en": "Did you see this sunset too?\nI just stood there for ages lol 🌅",
        "ja": "君もこの夕焼け見た？\nほんとにしばらく立ち止まっちゃった笑 🌅"}


class FakeClient:
    def __init__(self, reply, finish=None):
        self.calls, self.reply, self.finish = [], reply, finish
        self.models = SimpleNamespace(generate_content=self._gen)

    def _gen(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        out = self.reply() if callable(self.reply) else self.reply
        r = SimpleNamespace(text=out if isinstance(out, str) else json.dumps(out, ensure_ascii=False),
                            usage_metadata=SimpleNamespace(prompt_token_count=900, candidates_token_count=120))
        if self.finish:
            r.candidates = [SimpleNamespace(finish_reason=self.finish)]
        return r


@pytest.fixture
def cfg():
    c = copy.deepcopy(load_config(REPO_ROOT / "configs" / "v0.yaml"))
    c["feature_store"]["backend"] = "memory"
    c["translator"]["timeout_s"] = 1
    return c


def run(cfg, client, content=CONTENT, sender_locale="ko", counter=None):
    return translate.translate_postcard({"postcard_id": "pc1", "content": content, "sender_locale": sender_locale},
                                        cfg, client=client, counter=counter or MemoryCounter())


def failure(cfg, client, **kw) -> translate.TranslateFailure:
    with pytest.raises(translate.TranslateFailure) as e:
        run(cfg, client, **kw)
    return e.value


# ---------------------------------------------------------------- 정상

def test_translates_and_drops_source_language(cfg):
    client = FakeClient(GOOD)
    res = run(cfg, client)
    assert res["source_language"] == "ko"
    assert res["translations"] == {"en": GOOD["en"], "ja": GOOD["ja"]}  # 원문 언어 키는 뺀다, 줄바꿈·이모지 유지
    assert res["model_name"] == "parallel-translator" and res["model_version"] == "0.2.0"
    assert res["llm_model"] == cfg["translator"]["model"]
    call = client.calls[0]
    assert len(call["contents"]) == 1 and CONTENT in call["contents"][0]  # 텍스트만, 사진 없음
    assert call["config"].response_schema["propertyOrdering"] == ["source_language", "ko", "en", "ja"]
    assert call["config"].max_output_tokens == cfg["translator"]["max_output_tokens"]


def test_braces_in_content_do_not_break_prompt(cfg):
    content = "{name} 님께 {0} 안녕하세요"
    client = FakeClient({**GOOD, "ko": content})
    run(cfg, client, content=content)
    assert content in client.calls[0]["contents"][0]


def test_sender_locale_missing_is_hint_unknown(cfg):
    client = FakeClient({**GOOD})
    run(cfg, client, sender_locale=None)
    assert "unknown" in client.calls[0]["contents"][0]


# ---------------------------------------------------------------- 결과 정리

@pytest.mark.parametrize("lang,value,why", [
    ("en", "", "빈 값"), ("en", "   ", "공백뿐"),
    ("en", "a" * 801, "800자 초과(자르지 않고 뺀다)"),
    ("en", "Did you see this 노을 too?", "영어에 한글"),
    ("en", "Did you see this 夕焼け too?", "영어에 가나·한자"),
    ("ja", "Did you see this sunset too?", "일본어에 가나·한자 없음"),
    ("ja", "君もこの노을見た？", "일본어에 한글"),
    ("ja", None, "키는 있지만 null"),
])
def test_bad_language_is_dropped_alone(cfg, lang, value, why):
    other = "ja" if lang == "en" else "en"
    res = run(cfg, FakeClient({**GOOD, lang: value}))
    assert res["translations"] == {other: GOOD[other]}, why


def test_korean_target_needs_hangul(cfg):
    en_text = "Your photo looks just like my street 😊"
    reply = {"source_language": "en", "en": en_text, "ko": "Your photo looks just like my street 😊",
             "ja": "あなたの写真、うちの通りにそっくり😊"}
    res = run(cfg, FakeClient(reply), content=en_text, sender_locale="en")
    assert res["translations"] == {"ja": reply["ja"]}  # ko가 원문과 같고 한글도 없어 뺀다


def test_same_as_original_is_dropped(cfg):
    content = "OK!! 👍"
    reply = {"source_language": "en", "ko": "좋아!! 👍", "en": content, "ja": " OK!! 👍 "}  # 공백만 다른 원문 복사
    res = run(cfg, FakeClient(reply), content=content, sender_locale="en")
    assert res["translations"] == {"ko": "좋아!! 👍"}


def test_nothing_left_is_none_but_still_result(cfg):
    reply = {"source_language": "ko", "ko": CONTENT, "en": "", "ja": ""}
    res = run(cfg, FakeClient(reply))
    assert res["source_language"] == "ko" and res["translations"] is None


def test_other_language_maps_to_closest_and_all_three_can_be_kept(cfg):
    """프랑스어 엽서: 셋 중 가장 가까운 언어(en)로 판정하고 세 칸 모두 번역을 쓰면, en(원문 언어 키)만 뺀다."""
    content = "Ta photo ressemble à ma rue !"
    reply = {"source_language": "en", "ko": "네 사진이 우리 동네 거리랑 닮았어!", "en": "Your photo looks like my street!",
             "ja": "君の写真、うちの通りに似てる！"}
    res = run(cfg, FakeClient(reply), content=content, sender_locale="en")
    assert set(res["translations"]) == {"ko", "ja"}


# ---------------------------------------------------------------- 실패 분류

@pytest.mark.parametrize("reply,code", [
    ({**GOOD, "source_language": "unknown"}, "SOURCE_LANGUAGE_UNKNOWN"),   # 판정 불가
    ({**GOOD, "source_language": "zh"}, "SOURCE_LANGUAGE_UNKNOWN"),        # 셋 밖의 값
    ({k: v for k, v in GOOD.items() if k != "source_language"}, "SOURCE_LANGUAGE_UNKNOWN"),  # 키 누락
    ('{"source_language": "ko", "ko": "너도 이 노을', "INVALID_RESPONSE"),  # 깨진 JSON
    ("[]", "INVALID_RESPONSE"),
])
def test_permanent_failures_are_not_retried(cfg, reply, code):
    f = failure(cfg, FakeClient(reply))
    assert (f.code, f.retryable) == (code, False)


def test_max_tokens_cut_is_not_retried(cfg):
    f = failure(cfg, FakeClient(GOOD, finish="FinishReason.MAX_TOKENS"))
    assert (f.code, f.retryable) == ("INVALID_RESPONSE", False)


def test_daily_limit_is_not_retried(cfg):
    cfg["translator"]["daily_limit"] = 1
    counter, client = MemoryCounter(), FakeClient(GOOD)
    run(cfg, client, counter=counter)
    f = failure(cfg, client, counter=counter)
    assert (f.code, f.retryable) == ("DAILY_LIMIT_EXCEEDED", False) and len(client.calls) == 1


def test_timeout_and_api_error_are_retried(cfg):
    def slow():
        time.sleep(2)
        return GOOD

    def boom():
        raise ConnectionError("503 UNAVAILABLE")

    t = time.time()
    f = failure(cfg, FakeClient(slow))
    assert (f.code, f.retryable) == ("TRANSLATION_TIMEOUT", True) and time.time() - t < 1.8
    f = failure(cfg, FakeClient(boom))
    assert (f.code, f.retryable) == ("LLM_UNAVAILABLE", True)


def test_disabled_or_no_key_is_unavailable(cfg, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert translate.available(cfg) == "no_api_key"
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    assert translate.available(cfg) is None
    cfg["translator"]["enabled"] = False
    assert translate.available(cfg) == "disabled"


# ---------------------------------------------------------------- 엽서 내용은 로그·실패 메시지에 없다

SECRET = "비밀번호는 1234야 연락해 010-0000-0000"


@pytest.mark.parametrize("reply", [
    {"source_language": "ko", "ko": SECRET, "en": "The password is 1234, call me", "ja": "パスワードは1234だよ"},
    {"source_language": "ko", "ko": SECRET, "en": "비밀 1234", "ja": SECRET},          # 검사 실패 로그
    {"source_language": "unknown", "ko": SECRET, "en": "", "ja": ""},                  # 판정 불가
    '{"source_language": "ko", "ko": "' + SECRET,                                      # 깨진 JSON(응답에 원문)
])
def test_content_never_logged(cfg, caplog, reply):
    with caplog.at_level(logging.DEBUG):
        try:
            run(cfg, FakeClient(reply), content=SECRET)
        except translate.TranslateFailure as e:
            assert "1234" not in str(e) and "비밀" not in str(e)
    assert caplog.records
    for word in ("1234", "비밀", "password", "パスワード", "010"):
        assert word not in caplog.text


def test_token_log_format(cfg, caplog):
    with caplog.at_level("INFO", logger="dalm_ai.translate"):
        run(cfg, FakeClient(GOOD))
    assert "translate_postcard postcard_id=pc1 tokens={'in': 900, 'out': 120} ms=" in caplog.text


# ---------------------------------------------------------------- 언어별 검사, 스텁

def test_postcard_checks():
    check = {"max_chars": 800}
    assert i18n.valid_postcard_ko("좋아!! 👍", check) and not i18n.valid_postcard_ko("OK!!", check)
    assert i18n.valid_postcard_en("Me too!\nlol 😂", check) and not i18n.valid_postcard_en("Me too 笑", check)
    assert i18n.valid_postcard_ja("ソウル", check) and i18n.valid_postcard_ja("夕焼け", check)
    assert not i18n.valid_postcard_ja("서울 ソウル", check) and not i18n.valid_postcard_ja("Seoul", check)
    # 금지어·끝맺음 검사는 하지 않는다(사용자가 쓴 글)
    assert i18n.valid_postcard_en("It was destiny.", check) and i18n.valid_postcard_ko("추억이다", check)


def test_stub_translation_shape():
    cfg = load_config(REPO_ROOT / "configs" / "stub.yaml")
    res = stub.translate_postcard({"postcard_id": "p", "content": "夕焼け見た？"}, cfg)
    assert res["source_language"] == "ja" and set(res["translations"]) == {"ko", "en"}
    assert res["model_name"] == "parallel-translator" and res["model_version"].endswith("-stub")
    assert stub.translate_postcard({"postcard_id": "p", "content": "hi"}, cfg)["source_language"] == "en"


def test_long_english_translation_up_to_800_is_kept(cfg):
    """200자 한국어 엽서의 영어 번역은 400자를 넘는다(표본에서 최대 약 680자). 800자까지는 보낸다."""
    en = ("I took this on my way home from work. " * 18)[:680].strip()
    res = run(cfg, FakeClient({**GOOD, "en": en}))
    assert res["translations"]["en"] == en and len(en) > 400
