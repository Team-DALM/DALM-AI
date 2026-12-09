"""실제 백본으로 도는 모델 v0 테스트. 느리고 가중치를 내려받는다: uv run pytest -m model"""

import copy

import cv2
import numpy as np
import pytest
from PIL import Image

pytestmark = pytest.mark.model

skdata = pytest.importorskip("skimage.data")

from dalm_ai.config import REPO_ROOT, load_config  # noqa: E402
from dalm_ai.contracts import CHECKS  # noqa: E402
from dalm_ai.model.service import Engine  # noqa: E402
from dalm_ai.model.store import MemoryFeatureStore  # noqa: E402


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    root = tmp_path_factory.mktemp("storage")
    coffee = skdata.coffee()[:, 40:360]  # 4:5
    page = np.stack([skdata.page()] * 3, -1)
    qr = cv2.resize(cv2.QRCodeEncoder.create().encode("https://example.com"), (240, 240),
                    interpolation=cv2.INTER_NEAREST)
    with_qr = coffee.copy()
    with_qr[40:280, 40:280] = np.stack([qr] * 3, -1)
    images = {
        "coffee": coffee,
        "coffee_bokeh": np.concatenate([coffee[:200], cv2.GaussianBlur(coffee[200:], (0, 0), 8)]),
        "coffee_dark": (coffee * 0.04).astype(np.uint8),
        "coffee_blurry": cv2.GaussianBlur(coffee, (0, 0), 8),
        "coffee_qr": with_qr,
        "page": page,
        "astronaut": skdata.astronaut()[:, 51:461],
        "cat": skdata.chelsea()[:, 70:310],
    }
    for name, arr in images.items():
        Image.fromarray(np.ascontiguousarray(arr)).save(root / f"{name}.jpg", quality=92)

    cfg = copy.deepcopy(load_config(REPO_ROOT / "configs" / "v0.yaml"))
    cfg["storage"]["root"] = str(root)
    cfg["titler"]["enabled"] = False  # VLM 제목은 외부 호출이라 끈다
    return Engine(cfg, store=MemoryFeatureStore())


def validate(engine, name):
    return engine.validate_photo({"job_id": name, "photo_id": name, "storage_key": f"{name}.jpg",
                                  "checks": list(CHECKS)})


@pytest.mark.parametrize("name,expected", [
    ("coffee", None),
    ("coffee_bokeh", None),       # 의도한 아웃포커스는 통과
    ("astronaut", None),
    ("cat", None),
    ("coffee_dark", "TOO_DARK"),
    ("coffee_blurry", "TOO_BLURRY"),
    ("coffee_qr", "QR_OR_BARCODE"),
    ("page", "TEXT_DOMINANT"),
])
def test_validate(engine, name, expected):
    res = validate(engine, name)
    if expected is None:
        assert res["status"] == "PASSED", res
    else:
        assert res == {**res, "status": "REJECTED", "rejection_code": expected}


def test_extract_and_rerank(engine):
    for name in ["coffee", "coffee_bokeh", "astronaut", "cat"]:
        res = engine.extract_features({"photo_id": name, "storage_key": f"{name}.jpg"})
        assert {k: len(v) for k, v in res["vectors"].items()} == engine.cfg["encoder"]["dims"]
        assert "coffee" in res["labels"]["objects"] or not name.startswith("coffee")
    assert "cat" in engine.store.get("cat")["labels"]["objects"]

    sims = {c["photo_id"]: c["final_score"] for c in engine.rerank_candidates(
        {"source_photo_id": "coffee", "candidate_photo_ids": ["coffee_bokeh", "astronaut", "cat"]})["candidates"]}
    assert sims["coffee_bokeh"] == max(sims.values())
