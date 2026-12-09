"""AI 순간 제목(VLM) 테스트. Gemini는 가짜 클라이언트로 바꿔 네트워크 없이 돈다."""

import copy
import json
import time
from types import SimpleNamespace

import pytest
from PIL import Image
from test_model_unit import FakeBackbones, textured

from dalm_ai import title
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
        return SimpleNamespace(text=json.dumps(out, ensure_ascii=False))


GOOD = {"evidence": "파란 당구대 위의 공", "title": "푸른 천에 얹힌 공들"}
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
    assert run(cfg, vocab, client, cache) == ("푸른 천에 얹힌 공들", None)
    # 같은 사진 재요청은 다시 부르지 않고 같은 제목(멱등)
    assert run(cfg, vocab, client, cache) == ("푸른 천에 얹힌 공들", None)
    assert len(client.calls) == 1
    call = client.calls[0]
    assert call["model"] == cfg["titler"]["model"]
    # 사진 1장 + 라벨 힌트(한국어)
    assert len(call["contents"]) == 2 and "식당" in call["contents"][1] and "테이블" in call["contents"][1]


@pytest.mark.parametrize("reply,reason", [
    ({"evidence": "", "title": "당구대가 있어요"}, "invalid"),          # 문장
    ({"evidence": "", "title": "파란 당구대 위에 놓인 빨간 공과 노란 공"}, "invalid"),  # 너무 김
    ({"evidence": "", "title": "추억의 당구장"}, "invalid"),            # 금지어
    ({"evidence": "", "title": ""}, "invalid"),
])
def test_invalid_reply_falls_back(cfg, vocab, reply, reason):
    cache = MemoryFeatureStore()
    assert run(cfg, vocab, FakeClient(reply), cache) == (None, reason)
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

    assert run(cfg, vocab, FakeClient(boom)) == (None, "error")
    t = time.time()
    assert run(cfg, vocab, FakeClient(slow)) == (None, "timeout")
    assert time.time() - t < 1.8  # 끝까지 기다리지 않는다

    off = copy.deepcopy(cfg)
    off["titler"]["enabled"] = False
    client = FakeClient(GOOD)
    assert run(off, vocab, client) == (None, "disabled") and not client.calls

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert title.vlm_title("p0", IMG, LABELS, vocab, cfg, cache=MemoryFeatureStore(),
                           counter=MemoryCounter()) == (None, "no_api_key")


def test_daily_limit(cfg, vocab):
    cfg["titler"]["daily_limit"] = 2
    client, counter = FakeClient(GOOD), MemoryCounter()
    got = [run(cfg, vocab, client, counter=counter, photo_id=f"p{i}")[1] for i in range(3)]
    assert got == [None, None, "daily_limit"] and len(client.calls) == 2


def test_extract_features_uses_vlm_title_and_falls_back(cfg, tmp_path, monkeypatch):
    Image.fromarray(textured(0)).save(tmp_path / "p0.jpg")
    Image.fromarray(textured(1)).save(tmp_path / "p1.jpg")
    eng = Engine(cfg, backbones=FakeBackbones(), store=MemoryFeatureStore())
    cache, counter = MemoryFeatureStore(), MemoryCounter()

    replies = iter([GOOD, {"evidence": "", "title": "문장이에요"}])
    monkeypatch.setattr(title, "_cache_and_counter", lambda c: (cache, counter))
    monkeypatch.setattr(title, "_client", lambda c: FakeClient(lambda: next(replies)))

    a = eng.extract_features({"photo_id": "p0", "storage_key": "p0.jpg"})
    assert a["ai_title"] == "푸른 천에 얹힌 공들"
    assert a["model_version"] == cfg["models"]["encoder"]["version"]
    # VLM 응답이 검사에 걸리면 라벨 템플릿 제목
    b = eng.extract_features({"photo_id": "p1", "storage_key": "p1.jpg"})
    assert b["ai_title"] == make_title("p1", b["labels"], eng.vocab)
