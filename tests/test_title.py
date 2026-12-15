"""AI 순간 제목(VLM) 테스트. Gemini는 가짜 클라이언트로 바꿔 네트워크 없이 돈다."""

import copy
import json
import time
from types import SimpleNamespace

import pytest
from PIL import Image
from test_model_unit import FakeBackbones, textured

from dalm_ai import i18n, title
from dalm_ai.config import REPO_ROOT, load_config
from dalm_ai.explain import MemoryCounter
from dalm_ai.model.service import Engine
from dalm_ai.model.store import MemoryFeatureStore
from dalm_ai.model.text import Vocab, make_title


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
        return SimpleNamespace(text=text, usage_metadata=SimpleNamespace(prompt_token_count=1500,
                                                                         candidates_token_count=80))


TR = {"en": "Balls on Blue Felt", "ja": "青いラシャの上の球"}
GOOD = {"evidence": "파란 당구대 위의 공", "ko": "푸른 천에 얹힌 공들", **TR}
LABELS = {"scene": ["restaurant"], "objects": ["table"], "mood": ["lonely"]}


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(load_config(REPO_ROOT / "configs" / "v0.yaml"))
    c["storage"]["root"] = str(tmp_path)
    c["feature_store"]["backend"] = "memory"
    c["encoder"].pop("dims", None)
    c["validator"].pop("head", None)
    c["titler"]["timeout_s"] = 1
    return c


@pytest.fixture
def vocab(cfg):
    return Vocab(cfg["encoder"]["vocab"])


IMG = Image.fromarray(textured(0))


def run(cfg, vocab, client, cache=None, counter=None, photo_id="p0"):
    return title.vlm_title(photo_id, IMG, LABELS, vocab, cfg, client=client,
                           cache=cache if cache is not None else MemoryFeatureStore(),
                           counter=counter or MemoryCounter())


def test_vlm_title_is_returned_and_cached(cfg, vocab):
    client, cache = FakeClient(GOOD), MemoryFeatureStore()
    assert run(cfg, vocab, client, cache) == ("푸른 천에 얹힌 공들", TR, None)
    # 같은 사진 재요청은 다시 부르지 않고 같은 제목·번역(멱등)
    assert run(cfg, vocab, client, cache) == ("푸른 천에 얹힌 공들", TR, None)
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == cfg["titler"]["model"]
    # 사진 1장 + 라벨 힌트(한국어)
    assert len(call["contents"]) == 2 and "식당" in call["contents"][1] and "테이블" in call["contents"][1]


@pytest.mark.parametrize("reply,reason", [
    ({**TR, "evidence": "", "ko": "당구대가 있어요"}, "invalid"),          # 문장
    ({**TR, "evidence": "", "ko": "파란 당구대 위에 놓인 빨간 공과 노란 공"}, "invalid"),  # 너무 김
    ({**TR, "evidence": "", "ko": "추억의 당구장"}, "invalid"),            # 금지어
    ({**TR, "evidence": "", "ko": ""}, "invalid"),
    ({**TR, "evidence": "공"}, "invalid"),                                 # ko 키 없음
    ('{"evidence": "공", "ko": "푸른 천에', "invalid"),                    # 깨진 JSON(잘린 응답)
    ("[]", "invalid"),                                                    # 객체가 아님
])
def test_invalid_reply_falls_back(cfg, vocab, reply, reason):
    """한국어가 검사를 통과하지 못하면 영어·일본어가 멀쩡해도 번역 없이 템플릿(재시도하지 않음)."""
    cache = MemoryFeatureStore()
    assert run(cfg, vocab, FakeClient(reply), cache) == (None, None, reason)
    assert cache.get("p0") is None  # 실패는 저장하지 않는다(다음 요청에서 다시 시도)


def test_valid_allows_words_ending_with_da():
    """'다'로 끝나는 명사(바다)는 통과, 문장 어미는 거절."""
    check = title._prompt(load_config(REPO_ROOT / "configs" / "v0.yaml"))["check"]
    for ok in ("창가에 담긴 초록 바다", "푸른 천에 얹힌 공들", "호박빛 술잔"):
        assert title.valid(ok, check), ok
    for bad in ("바다가 예쁩니다", "바다예요", "바다가 있다", "푸른 바다.", "추억의 바다", "두 줄\n제목"):
        assert not title.valid(bad, check), bad


def test_error_timeout_and_switches(cfg, vocab, monkeypatch):
    def boom():
        raise RuntimeError("API 오류")

    def slow():
        time.sleep(2)
        return GOOD

    assert run(cfg, vocab, FakeClient(boom)) == (None, None, "error")
    t = time.time()
    assert run(cfg, vocab, FakeClient(slow)) == (None, None, "timeout")
    assert time.time() - t < 1.8  # 끝까지 기다리지 않는다

    off = copy.deepcopy(cfg)
    off["titler"]["enabled"] = False
    client = FakeClient(GOOD)
    assert run(off, vocab, client) == (None, None, "disabled") and not client.calls

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert title.vlm_title("p0", IMG, LABELS, vocab, cfg, cache=MemoryFeatureStore(),
                           counter=MemoryCounter()) == (None, None, "no_api_key")


def test_daily_limit(cfg, vocab):
    cfg["titler"]["daily_limit"] = 2
    client, counter = FakeClient(GOOD), MemoryCounter()
    got = [run(cfg, vocab, client, counter=counter, photo_id=f"p{i}")[2] for i in range(3)]
    assert got == [None, None, "daily_limit"] and len(client.calls) == 2


def test_extract_features_uses_vlm_title_and_falls_back(cfg, tmp_path, monkeypatch):
    Image.fromarray(textured(0)).save(tmp_path / "p0.jpg")
    Image.fromarray(textured(1)).save(tmp_path / "p1.jpg")
    eng = Engine(cfg, backbones=FakeBackbones(), store=MemoryFeatureStore())
    cache, counter = MemoryFeatureStore(), MemoryCounter()

    replies = iter([GOOD, {**TR, "evidence": "", "ko": "문장이에요"}])
    monkeypatch.setattr(title, "_cache_and_counter", lambda c: (cache, counter))
    monkeypatch.setattr(title, "_client", lambda c: FakeClient(lambda: next(replies)))

    a = eng.extract_features({"photo_id": "p0", "storage_key": "p0.jpg"})
    assert a["ai_title"] == "푸른 천에 얹힌 공들" and a["ai_title_translations"] == TR
    assert a["model_version"] == cfg["models"]["encoder"]["version"]
    # VLM 응답이 검사에 걸리면 라벨 템플릿 제목
    b = eng.extract_features({"photo_id": "p1", "storage_key": "p1.jpg"})
    assert b["ai_title"] == make_title("p1", b["labels"], eng.vocab)
    assert b["ai_title_translations"] is None


# ---------------------------------------------------------------- 영어·일본어 제목

def test_one_call_returns_three_languages_in_schema_order(cfg, vocab):
    client = FakeClient(GOOD)
    run(cfg, vocab, client)
    conf = client.calls[0]["config"]
    assert conf.response_mime_type == "application/json"
    # Gemini는 스키마 키 순서대로 쓴다: 근거 → 한국어 → 영어 → 일본어(한국어를 먼저 정하게)
    assert conf.response_schema["propertyOrdering"] == ["evidence", "ko", "en", "ja"]
    assert conf.max_output_tokens == cfg["titler"]["max_output_tokens"]


@pytest.mark.parametrize("lang,value", [
    ("en", ""), ("en", "   "),
    ("en", "Balls Resting on the Blue Felt of an Old Pool Table"),  # 40자 초과(자르지 않고 뺀다)
    ("en", "Balls on blue felt"),                                    # Title Case 아님
    ("en", "The Balls Are on the Table"),                            # 문장
    ("en", "Balls on Blue Felt."), ("en", "\"Balls on Blue Felt\""),   # 마침표·따옴표
    ("en", "Balls on 파란 Felt"),                                     # 한글
    ("en", "Beautiful Blue Felt"),                                   # 뻔한 말
    ("ja", ""), ("ja", "青いラシャの上に並んだたくさんのビリヤードの球たち"),  # 20자 초과
    ("ja", "「青いラシャの球」"), ("ja", "青いラシャの上の球。"),            # 「」·마침표
    ("ja", "青い천の球"),                                             # 한글
    ("ja", "Blue Felt"),                                             # 가나·한자 없음
    ("ja", "球が並んでいます"),                                        # 문장
])
def test_bad_translation_drops_only_that_language(cfg, vocab, lang, value):
    other = "ja" if lang == "en" else "en"
    cache = MemoryFeatureStore()
    title_, tr, reason = run(cfg, vocab, FakeClient({**GOOD, lang: value}), cache)
    assert title_ == GOOD["ko"] and reason is None      # 한국어는 그대로
    assert tr == {other: TR[other]}                      # 실패한 언어만 빠진다
    assert cache.get("p0")["translations"] == tr


def test_no_translation_passes_gives_none(cfg, vocab):
    title_, tr, reason = run(cfg, vocab, FakeClient({**GOOD, "en": "", "ja": None}))
    assert (title_, tr, reason) == (GOOD["ko"], None, None)
    # 키가 아예 없어도 한국어만 쓴다
    reply = {"evidence": "공", "ko": GOOD["ko"]}
    assert run(cfg, vocab, FakeClient(reply), photo_id="p1") == (GOOD["ko"], None, None)


@pytest.mark.parametrize("value", ["Pines Mirrored in the Water", "A Single Amber Glass", "Clouds over the Old Ramparts",
                                   "Neon Pooled on the Table", "Late-Night Bus Stop", "Spring in a Glass"])
def test_valid_title_en_accepts(value):
    check = title._prompt(load_config(REPO_ROOT / "configs" / "v0.yaml"))["check_en"]
    assert i18n.valid_title_en(value, check), value


@pytest.mark.parametrize("value", ["水面に映る松", "琥珀色のグラス", "ネオンの溜まる食卓", "雲のかかる城壁", "ひだまり", "夕焼けがにじむ路地"])
def test_valid_title_ja_accepts(value):
    check = title._prompt(load_config(REPO_ROOT / "configs" / "v0.yaml"))["check_ja"]
    assert i18n.valid_title_ja(value, check), value


def test_v1_prompt_still_works_without_translations(cfg, vocab):
    """지시문을 v1로 되돌리면(title 키, check_en·check_ja 없음) 한국어만 쓰고 번역은 None."""
    cfg["titler"]["prompt"] = "configs/prompts/ai_title_v1.yaml"
    reply = {"evidence": "공", "title": GOOD["ko"], **TR}
    assert run(cfg, vocab, FakeClient(reply)) == (GOOD["ko"], None, None)


def test_token_log(cfg, vocab, caplog):
    with caplog.at_level("INFO", logger="dalm_ai.title"):
        run(cfg, vocab, FakeClient(GOOD))
    assert "ai_title photo_id=p0 tokens={'in': 1500, 'out': 80}" in caplog.text


def test_cache_namespace_separates_prompt_versions(cfg):
    """옛 캐시(v1 지시문, 번역 없음)와 키 공간이 달라 섞이지 않는다."""
    old = copy.deepcopy(cfg)
    old["models"]["titler"]["version"] = "0.1.0"
    old["titler"]["prompt"] = "configs/prompts/ai_title_v1.yaml"
    assert title.cache_namespace(old) == "dalm:title:parallel-titler:v0.1:ai_title_v1"
    assert title.cache_namespace(cfg) == "dalm:title:parallel-titler:v0.2:ai_title_v2"
    same_version = copy.deepcopy(old)
    same_version["titler"]["prompt"] = "configs/prompts/ai_title_v2.yaml"  # 버전을 깜빡 안 올려도 지시문으로 갈린다
    assert title.cache_namespace(same_version) != title.cache_namespace(old)


def test_redis_cache_round_trip_keeps_translations(cfg, vocab, monkeypatch):
    import fakeredis

    from dalm_ai.model.store import RedisFeatureStore
    r = fakeredis.FakeRedis()
    old_ns = "dalm:title:parallel-titler:v0.1"            # 지난 배포(v1)가 쓰던 키 공간
    RedisFeatureStore("unused", old_ns, 60, client=r).put("p0", {"title": "옛 제목"})
    cache = RedisFeatureStore("unused", title.cache_namespace(cfg), 60, client=r)
    client = FakeClient(GOOD)
    assert run(cfg, vocab, client, cache) == (GOOD["ko"], TR, None)   # 옛 제목을 읽지 않고 새로 부른다
    assert run(cfg, vocab, client, cache) == (GOOD["ko"], TR, None)   # 두 번째는 캐시에서, 번역도 함께
    assert len(client.calls) == 1
