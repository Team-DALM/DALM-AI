"""모델 v0 단위 테스트. 백본은 가짜로 바꿔 빠르게 돈다(실제 백본은 test_model_e2e.py)."""

import copy
import hashlib

import cv2
import fakeredis
import numpy as np
import pytest
from PIL import Image

from dalm_ai.config import REPO_ROOT, load_config
from dalm_ai.contracts import CHECKS, ELEMENTS
from dalm_ai.model import features as F
from dalm_ai.model.service import Engine, FeaturesNotFound
from dalm_ai.model.store import MemoryFeatureStore, RedisFeatureStore
from dalm_ai.model.text import Vocab, has_batchim, make_explanation, make_title


class FakeBackbones:
    """이미지 픽셀에서 결정적으로 만든 가짜 임베딩."""

    def clip_image(self, img):
        v = np.asarray(img.resize((16, 16)), dtype=np.float32).ravel()
        return F.l2n(v - v.mean())

    def scene_image(self, img, clip_emb):
        v = np.asarray(img.resize((8, 10)), dtype=np.float32).ravel()
        return F.l2n(v - v.mean())

    def zero_shot(self, emb, prompts, temperature):
        seed = int.from_bytes(hashlib.sha256("|".join(prompts).encode()).digest()[:4], "big")
        text = np.random.default_rng(seed).normal(size=(len(prompts), emb.size))
        text /= np.linalg.norm(text, axis=1, keepdims=True)
        logits = temperature * 0.1 * (text @ emb)
        e = np.exp(logits - logits.max())
        return e / e.sum()

    def dino_attention(self, img, width):
        return np.asarray(img.convert("L").resize((16, 20)), dtype=np.float32) + 1.0

    def nsfw_prob(self, img):
        return 0.0


def textured(seed=0, h=500, w=400) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(0, 255, (10, 8, 3), dtype=np.uint8), (w, h), interpolation=cv2.INTER_CUBIC)
    noise = rng.integers(-40, 40, (h, w, 3))
    return np.clip(base.astype(int) + noise, 0, 255).astype(np.uint8)


@pytest.fixture
def cfg(tmp_path):
    c = copy.deepcopy(load_config(REPO_ROOT / "configs" / "v0.yaml"))
    c["storage"]["root"] = str(tmp_path)
    c["feature_store"]["backend"] = "memory"
    c["encoder"].pop("dims", None)  # 가짜 백본은 차원이 다르다
    c["validator"].pop("head", None)  # 학습 헤드는 실제 CLIP(512) 기준 → 헤드 테스트는 따로
    c["titler"]["enabled"] = False  # VLM 제목은 test_title.py에서(키가 있어도 외부 호출 안 함)
    return c


@pytest.fixture
def engine(cfg, tmp_path):
    for i in range(4):
        Image.fromarray(textured(i)).save(tmp_path / f"p{i}.jpg")
    return Engine(cfg, backbones=FakeBackbones(), store=MemoryFeatureStore())


# ---------------------------------------------------------------- 품질 규칙

def test_quality_rules(cfg):
    q = cfg["validator"]["quality"]
    sharp = textured()
    assert F.quality_rejections(F.quality_stats(sharp, q), q) == []
    dark = (sharp * 0.03).astype(np.uint8)
    assert "TOO_DARK" in F.quality_rejections(F.quality_stats(dark, q), q)
    blurry = cv2.GaussianBlur(sharp, (0, 0), 10)
    assert F.quality_rejections(F.quality_stats(blurry, q), q) == ["TOO_BLURRY"]


def test_intentional_out_of_focus_passes(cfg):
    q = cfg["validator"]["quality"]
    img = cv2.GaussianBlur(textured(), (0, 0), 10)
    img[180:320, 140:260] = textured(1)[180:320, 140:260]  # 가운데 피사체만 선명
    assert F.quality_rejections(F.quality_stats(img, q), q) == []


def test_night_scene_with_lights_is_not_too_dark(cfg):
    q = cfg["validator"]["quality"]
    night = (textured() * 0.03).astype(np.uint8)
    for y, x in [(100, 100), (300, 250), (420, 80)]:
        cv2.circle(night, (x, y), 12, (255, 230, 180), -1)
    assert "TOO_DARK" not in F.quality_rejections(F.quality_stats(night, q), q)


def test_qr_detection_requires_decode_and_reports_area():
    img = textured()
    assert not F.detect_codes(img)["qr_decoded"]
    qr = cv2.resize(cv2.QRCodeEncoder.create().encode("hello"), (200, 200), interpolation=cv2.INTER_NEAREST)
    img[50:250, 50:250] = np.stack([qr] * 3, -1)
    found = F.detect_codes(img)
    assert found["qr_decoded"] and 0.10 < found["qr_area"] < 0.25  # 200x200 / 400x500 (여백 제외)


def test_small_qr_in_scene_passes_area_rule(cfg):
    img = textured()
    qr = cv2.resize(cv2.QRCodeEncoder.create().encode("menu"), (40, 40), interpolation=cv2.INTER_NEAREST)
    img = cv2.resize(img, (1600, 2000))
    img[100:140, 100:140] = np.stack([qr] * 3, -1)
    found = F.detect_codes(img)
    assert found["qr_area"] < cfg["validator"]["code"]["qr_min_area"]


def test_color_and_composition_vectors(cfg):
    ecfg = cfg["encoder"]
    a, b = textured(0), textured(1)
    ca, cb = F.color_vector(a, ecfg["color"]), F.color_vector(b, ecfg["color"])
    assert ca.shape == (ecfg["color"]["ab_bins"] ** 2 + ecfg["color"]["l_bins"],)
    assert np.isclose(np.linalg.norm(ca), 1) and np.isclose(ca @ F.color_vector(a, ecfg["color"]), 1)
    assert ca @ cb < 0.999

    attn = np.ones((20, 16))
    attn[:6, :5] = 10  # 왼쪽 위 피사체
    comp = F.composition_vector(attn, a, ecfg["composition"])
    c = ecfg["composition"]
    assert comp.shape == (c["saliency_grid"] ** 2 + c["edge_grid"] ** 2 * c["edge_bins"],)
    assert np.isclose(np.linalg.norm(comp), 1)


# ---------------------------------------------------------------- 제목·설명

def test_vocab_titles_and_explanations(cfg):
    vocab = Vocab(cfg["encoder"]["vocab"])
    labels = {"scene": ["alley", "evening", "rainy"], "objects": ["umbrella"], "mood": ["calm"]}
    for i in range(30):
        t = make_title(f"photo-{i}", labels, vocab)
        assert 0 < len(t) <= 100 and "{" not in t
    assert make_title("x", {"scene": [], "objects": [], "mood": []}, vocab) == "오늘의 순간"

    # 공통 라벨 하나 → 한 문장
    assert make_explanation(["scene", "object_action"], {"scene": ["alley", "evening"], "objects": [], "mood": []},
                            vocab) == "두 사진 모두 저녁 골목을 담고 있어요."
    assert make_explanation(["object_action", "mood"], {"scene": [], "objects": ["cat"], "mood": []},
                            vocab) == "두 사진 모두 고양이가 보여요."
    # 두 요소를 한 문장으로(문장 안 순서는 장면 → 사물 → 분위기 → 구도 → 색감)
    assert make_explanation(["mood", "scene"], {"scene": ["alley"], "objects": [], "mood": ["calm"]},
                            vocab) == "두 사진 모두 골목을 담고 있고, 분위기도 차분해요."
    assert make_explanation(["mood", "object_action"], {"scene": [], "objects": ["coffee"], "mood": ["fresh"]},
                            vocab) == "두 사진 모두 커피가 보이고, 분위기도 상쾌해요."
    assert make_explanation(["color", "scene"], {"scene": ["night"], "objects": [], "mood": []},
                            vocab) == "두 사진 모두 밤을 담고 있고, 색감도 닮았어요."
    assert make_explanation(["mood", "composition"], {"scene": [], "objects": [], "mood": ["lonely"]},
                            vocab) == "두 사진 모두 분위기가 쓸쓸하고, 구도도 닮았어요."
    # 공통 라벨이 없으면 라벨 없는 문장
    none = {"scene": [], "objects": [], "mood": []}
    assert make_explanation(["mood", "color"], none, vocab) == "두 사진의 분위기가 닮았어요."
    assert make_explanation(["composition", "color"], none, vocab) == "두 사진의 구도와 색감이 닮았어요."
    assert has_batchim("골목") and not has_batchim("카페")


# ---------------------------------------------------------------- 엔진(가짜 백본)

def test_validate_contract(engine):
    res = engine.validate_photo({"job_id": "j", "photo_id": "p0", "storage_key": "p0.jpg", "checks": list(CHECKS)})
    assert res["job_id"] == "j" and res["model_name"] == "parallel-validator"
    if res["status"] == "PASSED":
        assert set(res["scores"]) == {"quality", "safety"} and "processing_time_ms" in res
    else:
        assert set(res) == {"job_id", "status", "rejection_code", "model_name", "model_version"}


def test_split_content_probability_is_caught_by_sum(engine, monkeypatch):
    """앱 화면처럼 스크린샷·광고로 확률이 갈라져 둘 다 임계값 아래면 합으로 거절한다."""
    photo = engine.photo("p0", "p0.jpg")
    split = {"SCREENSHOT": 0.22, "ADVERTISEMENT": 0.30, "TEXT_DOMINANT": 0.10, "SENSITIVE_INFORMATION": 0.0}
    monkeypatch.setattr(engine, "content_probs", lambda p: split)
    codes, _, raw = engine.check(photo, ["SCREENSHOT", "TEXT_DOMINANT", "ADVERTISEMENT"])
    assert codes == ["ADVERTISEMENT"] and np.isclose(raw["content_sum"], 0.62)

    low = {k: v / 2 for k, v in split.items()}
    monkeypatch.setattr(engine, "content_probs", lambda p: low)
    assert engine.check(photo, ["SCREENSHOT", "TEXT_DOMINANT", "ADVERTISEMENT"])[0] == []


def test_validator_head_decides_screenshot_text_ad(engine, monkeypatch):
    """헤드가 있으면 스크린샷·텍스트·광고는 헤드로, 민감정보는 zero-shot으로 판정한다."""
    from dalm_ai.model.service import ValidatorHead
    photo = engine.photo("p0", "p0.jpg")
    d = photo.clip.size
    classes = ["PASSED", "SCREENSHOT", "TEXT_DOMINANT", "ADVERTISEMENT"]
    W = np.zeros((4, d), np.float32)
    b = np.array([0.0, 3.0, 0.0, 0.0], np.float32)  # SCREENSHOT 확률 ≈ 0.87
    engine.head = ValidatorHead(W, b, classes, threshold=0.45, blend=0.5)
    zs = {"SCREENSHOT": 0.2, "TEXT_DOMINANT": 0.0, "ADVERTISEMENT": 0.8, "SENSITIVE_INFORMATION": 0.5}
    monkeypatch.setattr(engine, "content_probs", lambda p: zs)
    codes, _, raw = engine.check(photo, ["SCREENSHOT", "TEXT_DOMINANT", "ADVERTISEMENT", "SENSITIVE_INFORMATION"])
    # 섞은 점수: 스크린샷 (0.87+0.2)/2 ≈ 0.53 > 광고 (0.04+0.8)/2 ≈ 0.42 → 스크린샷 하나. 민감정보는 zero-shot 0.40 이상
    assert codes == ["SCREENSHOT", "SENSITIVE_INFORMATION"] and raw["head_screenshot"] > 0.8
    assert np.isclose(raw["mix_screenshot"], 0.5 * raw["head_screenshot"] + 0.1)

    engine.head = ValidatorHead(W, np.zeros(4, np.float32), classes, threshold=0.45, blend=0.5)  # 헤드 모두 0.25
    monkeypatch.setattr(engine, "content_probs", lambda p: {**zs, "ADVERTISEMENT": 0.5})
    assert engine.check(photo, ["SCREENSHOT", "ADVERTISEMENT"])[0] == []  # 광고 (0.25+0.5)/2 = 0.375 < 0.45


def test_validate_missing_image_raises(engine):
    with pytest.raises(FileNotFoundError):
        engine.validate_photo({"job_id": "j", "photo_id": "nope", "storage_key": "nope.jpg", "checks": ["QUALITY"]})


def test_storage_key_cannot_escape_root(engine):
    with pytest.raises(ValueError):
        engine.extract_features({"photo_id": "x", "storage_key": "../../etc/passwd"})


def test_extract_contract_and_idempotent(engine, cfg):
    a = engine.extract_features({"photo_id": "p0", "storage_key": "p0.jpg"})
    engine._cache.clear()
    assert a == engine.extract_features({"photo_id": "p0", "storage_key": "p0.jpg"})
    assert set(a["vectors"]) == set(ELEMENTS)
    for v in a["vectors"].values():
        assert np.isclose(np.linalg.norm(v), 1, atol=1e-5)
    assert set(a["labels"]) == {"scene", "objects", "mood"}
    assert 0 <= a["attributes"]["warm_light"] <= 1
    assert 0 < len(a["ai_title"]) <= 100
    assert engine.store.get("p0")["vectors"] == a["vectors"]


def test_extract_rejects_dimension_mismatch(engine, cfg):
    cfg["encoder"]["dims"] = {e: 3 for e in ELEMENTS}
    with pytest.raises(RuntimeError, match="차원"):
        engine.extract_features({"photo_id": "p0", "storage_key": "p0.jpg"})


def test_rerank(engine, cfg):
    for i in range(4):
        engine.extract_features({"photo_id": f"p{i}", "storage_key": f"p{i}.jpg"})
    cfg["reranker"]["scene_min"] = 0.0
    res = engine.rerank_candidates({"source_photo_id": "p0", "candidate_photo_ids": ["p1", "p2", "p3", "missing"]})
    assert res["model_name"] == "parallel-reranker" and res["match_threshold"] == cfg["reranker"]["match_threshold"]
    assert [c["photo_id"] for c in res["candidates"]] != [] and "missing" not in [c["photo_id"] for c in res["candidates"]]
    finals = [c["final_score"] for c in res["candidates"]]
    assert finals == sorted(finals, reverse=True)
    for c in res["candidates"]:
        assert 0 <= c["final_score"] <= 1 and set(c["scores"]) == set(ELEMENTS)
        assert 2 <= len(c["explanation_factors"]) <= 3

    # 자기 자신이 가장 높다(부드러운 변환이라 1.0에 가깝지만 정확히 1은 아니다)
    self_res = engine.rerank_candidates({"source_photo_id": "p0", "candidate_photo_ids": ["p0", "p1", "p2"]})
    assert self_res["candidates"][0]["photo_id"] == "p0" and self_res["candidates"][0]["final_score"] > 0.95

    cfg["reranker"]["scene_min"] = 1.01
    assert engine.rerank_candidates({"source_photo_id": "p0", "candidate_photo_ids": ["p1"]})["candidates"] == []


def test_rerank_without_source_features_fails(engine):
    with pytest.raises(FeaturesNotFound):
        engine.rerank_candidates({"source_photo_id": "unknown", "candidate_photo_ids": ["p1"]})


def test_soft_score_is_monotonic_and_unsaturated():
    from dalm_scoring import soft_score
    lo, hi = 0.2, 0.5
    xs = np.array([soft_score(c, lo, hi) for c in [0.0, 0.2, 0.35, 0.5, 0.6, 0.8, 1.0]])
    assert xs[0] == xs[1] == 0.0 and np.isclose(xs[3], 0.9)
    assert np.all(np.diff(xs[1:]) > 0) and xs[-1] < 1.0  # 상한 위에서도 순서가 살아 있다


def test_common_labels_relaxed_and_people_gate(engine):
    v = engine.vocab
    objs, moods = list(v.objects), list(v.moods)

    def feat(obj_p: dict, mood_p: dict, objects, mood, people=True):
        # 지정한 확률 외의 나머지는 다른 항목에 고르게 나눠 합이 1이 되게
        o = np.full(len(objs), (1 - sum(obj_p.values())) / (len(objs) - len(obj_p)))
        m = np.full(len(moods), (1 - sum(mood_p.values())) / (len(moods) - len(mood_p)))
        for c, p in obj_p.items():
            o[objs.index(c)] = p
        for c, p in mood_p.items():
            m[moods.index(c)] = p
        vec = {"object_action": list(F.l2n(o / o.sum())), "mood": list(F.l2n(m / m.sum()))}
        return {"vectors": vec, "labels": {"scene": ["cafe"], "objects": objects, "mood": mood}, "people": people}

    # 커피가 한쪽 라벨에만 있어도 두 사진 모두 확률이 충분하면 공통으로 본다
    a = feat({"coffee": 0.5, "window": 0.2}, {"fresh": 0.6}, ["coffee", "window"], ["fresh"])
    b = feat({"table": 0.4, "coffee": 0.10}, {"fresh": 0.5}, ["table"], ["fresh"])
    common = engine.common_labels(a, b)
    assert common["scene"] == ["cafe"] and common["objects"] == ["coffee"] and common["mood"] == ["fresh"]

    # 한쪽에 사람이 없으면(동물 무리) 사람·행동 라벨은 공통으로 쓰지 않는다
    c = feat({"crowd": 0.4, "waterfowl": 0.3}, {}, ["crowd", "waterfowl"], [])
    d = feat({"crowd": 0.3, "waterfowl": 0.4}, {}, ["waterfowl"], [], people=False)
    assert engine.common_labels(c, d)["objects"] == ["waterfowl"]

    # 구체적인 공통 사물이 없으면 상위 묶음: 곰 vs 거위 → 동물, 커피 vs 음료 → 음료
    bear = feat({"wild_animal": 0.5}, {}, ["wild_animal"], [], people=False)
    geese = feat({"waterfowl": 0.5}, {}, ["waterfowl"], [], people=False)
    assert engine.common_labels(bear, geese)["objects"] == ["animal"]
    assert make_explanation(["object_action", "color"], engine.common_labels(bear, geese), v) \
        == "두 사진 모두 동물이 보이고, 색감도 닮았어요."
    coffee = feat({"coffee": 0.2, "drink": 0.07}, {}, ["coffee"], [])
    beer = feat({"drink": 0.09, "coffee": 0.05}, {}, [], [])
    assert engine.common_labels(coffee, beer)["objects"] == ["beverage"]


def test_people_gate_drops_person_labels(engine, monkeypatch):
    photo = engine.photo("p0", "p0.jpg")
    obj_prompts = engine.vocab.object_prompts()
    crowd = list(engine.vocab.objects).index("crowd")
    real = engine.bb.zero_shot

    def fake(emb, prompts, t):
        if prompts == obj_prompts:  # 사물은 "사람들"이 가장 높게
            p = np.full(len(prompts), 0.5 / (len(prompts) - 1)); p[crowd] = 0.5
            return p
        if prompts == tuple(engine.cfg["encoder"]["people"]["prompts"]):
            return np.array([0.3, 0.6, 0.05, 0.05])  # 동물 사진: 사람보다 동물이 높다
        return real(emb, prompts, t)
    monkeypatch.setattr(engine.bb, "zero_shot", fake)
    _, labels, info = engine.encode(photo)
    assert info["people"] is False and "crowd" not in labels["objects"]


def test_not_with_drops_fish_on_food(engine, monkeypatch):
    photo = engine.photo("p0", "p0.jpg")
    obj_prompts = engine.vocab.object_prompts()
    codes = list(engine.vocab.objects)
    real = engine.bb.zero_shot

    def fake(emb, prompts, t):
        if prompts == obj_prompts:  # 회 접시: 음식 0.4, 물고기 0.3
            p = np.full(len(prompts), 0.3 / (len(prompts) - 2))
            p[codes.index("food")], p[codes.index("fish")] = 0.4, 0.3
            return p
        return real(emb, prompts, t)
    monkeypatch.setattr(engine.bb, "zero_shot", fake)
    assert engine.encode(photo)[1]["objects"] == ["food"]


def test_redis_feature_store_roundtrip():
    client = fakeredis.FakeRedis()
    store = RedisFeatureStore("unused", "dalm:features:parallel-encoder:v0", ttl_s=60, client=client)
    store.put("p0", {"vectors": {"scene": [1.0]}, "labels": {"scene": []}})
    assert store.get("p0") == {"vectors": {"scene": [1.0]}, "labels": {"scene": []}}
    assert store.get("p1") is None
    assert 0 < client.ttl("dalm:features:parallel-encoder:v0:p0") <= 60
