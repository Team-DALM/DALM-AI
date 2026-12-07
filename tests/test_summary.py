"""한 달 요약(ai.summarize_moments)과 따뜻한 빛 점수 테스트."""

import copy

import numpy as np
import pytest

from dalm_ai import stub
from dalm_ai.config import REPO_ROOT, load_config
from dalm_ai.model import features as F
from dalm_ai.summary import summarize_moments


@pytest.fixture(params=["v0.yaml", "stub.yaml"])
def cfg(request):
    return copy.deepcopy(load_config(REPO_ROOT / "configs" / request.param))


def moment(scene, mood=(), objects=(), warm=None):
    m = {"labels": {"scene": list(scene), "objects": list(objects), "mood": list(mood)}}
    if warm is not None:
        m["attributes"] = {"warm_light": warm}
    return m


def test_summary_builds_headline_tags_and_rankings(cfg):
    moments = (
        [moment(["sky_view", "evening"], ["calm"], warm=0.8)] * 4
        + [moment(["window_side", "evening", "rainy"], ["calm"], warm=0.7)] * 3
        + [moment(["street", "night"], ["lonely"], warm=0.6)] * 2
    )
    res = summarize_moments({"summary_id": "u1-2026-08", "moments": moments}, cfg)
    assert res["status"] == "OK" and res["moment_count"] == 9 and res["summary_id"] == "u1-2026-08"
    assert [s["label"] for s in res["top_scenes"]] == ["하늘", "창가", "거리"]
    assert [s["count"] for s in res["top_scenes"]] == [4, 3, 2]
    assert res["top_moods"][0] == {"code": "calm", "label": "차분함", "count": 7}
    assert res["top_times"][0]["label"] == "저녁"
    assert res["warm_light"] == pytest.approx(0.722, abs=1e-3)
    # 저녁 7 > 하늘 4 > 창가 3 = 비 3(같은 수면 장소 먼저)
    assert res["tags"] == ["저녁빛", "하늘", "창가", "비"]
    assert res["headline"] == "당신은 빛이 머무는 차분한 하늘을 자주 담았어요."
    assert res["title"] == "빛이 머무는 차분한 하늘을 자주 바라본 한 달이었어요."
    assert res["model_name"] == "parallel-summarizer"


def test_summary_is_idempotent_and_order_independent(cfg):
    moments = [moment(["alley"], ["calm"], warm=0.3), moment(["cafe"], ["warm"], warm=0.2),
               moment(["alley"], ["warm"], warm=0.25)]
    a = summarize_moments({"moments": moments}, cfg)
    b = summarize_moments({"moments": list(reversed(moments))}, cfg)
    assert a == b
    # 따뜻한 빛 평균 0.25 → 차가운 구절, 분위기는 warm 2 > calm 1 → 따뜻한, 장소는 골목 2 > 카페 1
    assert a["headline"] == "당신은 푸른 빛이 감도는 따뜻한 골목을 자주 담았어요."


def test_summary_not_enough_and_unknown_codes(cfg):
    res = summarize_moments({"moments": [moment(["alley", "seaside_old"], ["nope"])]}, cfg)
    assert res["status"] == "NOT_ENOUGH" and res["title"] is None and res["tags"] == []
    assert res["headline"] == "기록이 쌓이면 나의 시선을 분석해 드려요."
    assert res["top_scenes"] == [{"code": "alley", "label": "골목", "count": 1}]  # 모르는 코드는 건너뜀
    assert res["warm_light"] is None

    empty_place = summarize_moments({"moments": [moment(["evening"])] * 3}, cfg)
    assert empty_place["headline"] == "당신은 장면을 자주 담았어요."

    with pytest.raises(ValueError):
        summarize_moments({}, cfg)


def test_warm_light_orders_cool_neutral_warm():
    lcfg = load_config(REPO_ROOT / "configs" / "v0.yaml")["encoder"]["light"]
    solid = lambda rgb: np.full((200, 160, 3), rgb, dtype=np.uint8)
    blue, gray, orange = (F.warm_light(solid(c), lcfg) for c in [(70, 120, 200), (128, 128, 128), (230, 150, 60)])
    assert blue < 0.2 and abs(gray - 0.5) < 0.02 and orange > 0.8
    assert F.warm_light(solid((3, 3, 3)), lcfg) == 0.5  # 너무 어두우면 판단하지 않음


def test_stub_extract_has_warm_light_and_real_vocab_codes():
    cfg = load_config(REPO_ROOT / "configs" / "stub.yaml")
    from dalm_ai.model.text import Vocab
    v = Vocab(cfg["summary"]["vocab"])
    for i in range(20):
        res = stub.extract_features({"photo_id": f"p{i}"}, cfg)
        assert 0 <= res["attributes"]["warm_light"] <= 1
        for code in res["labels"]["scene"] + res["labels"]["objects"] + res["labels"]["mood"]:
            assert code in v.entry, code


def test_labels_ko_json_matches_vocab(tmp_path):
    """docs/labels-ko.json이 어휘와 어긋나면 실패: scripts/export_labels.py를 다시 실행할 것."""
    import json
    import subprocess
    import sys
    out = tmp_path / "labels.json"
    subprocess.run([sys.executable, str(REPO_ROOT / "scripts" / "export_labels.py"), "--out", str(out)],
                   check=True, capture_output=True)
    assert json.loads(out.read_text(encoding="utf-8")) == json.loads(
        (REPO_ROOT / "docs" / "labels-ko.json").read_text(encoding="utf-8"))
