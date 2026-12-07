"""Backend용 점수 패키지(packages/dalm-scoring). 워커 재정렬과 같은 구현인지, Backend 입력 형식으로도 도는지."""

import math
import random
import sys
import tomllib

import pytest

import dalm_scoring
from dalm_ai.config import REPO_ROOT, load_config

sys.path.insert(0, str(REPO_ROOT / "scripts"))
import export_scoring  # noqa: E402

scorer = dalm_scoring.load_scorer()
DIMS = scorer.config["encoder"]["dims"]
V = scorer.vocab


def unit(rng, n, positive=False):
    v = [abs(rng.gauss(0, 1)) if positive else rng.gauss(0, 1) for _ in range(n)]
    s = math.sqrt(sum(x * x for x in v))
    return [x / s for x in v]


def photo(seed, labels=None):
    rng = random.Random(seed)
    vec = {e: unit(rng, DIMS[e], positive=e in ("object_action", "mood")) for e in dalm_scoring.ELEMENTS}
    return {"vectors": vec, "labels": labels or {"scene": ["cafe", "evening"], "objects": ["coffee"], "mood": ["calm"]}}


def near(base, seed, noise=0.15):
    """base와 닮은 사진(벡터에 약한 잡음)."""
    rng = random.Random(seed)
    vec = {}
    for e, v in base["vectors"].items():
        w = [x + noise * rng.gauss(0, 1) / math.sqrt(len(v)) for x in v]
        if e in ("object_action", "mood"):
            w = [abs(x) for x in w]
        s = math.sqrt(sum(x * x for x in w))
        vec[e] = [x / s for x in w]
    return {"vectors": vec, "labels": base["labels"]}


def test_packaged_config_is_in_sync_with_worker_config():
    assert (REPO_ROOT / "packages/dalm-scoring/src/dalm_scoring/scoring.json").read_text(encoding="utf-8") \
        == export_scoring.render(), "uv run python scripts/export_scoring.py 로 다시 만드세요"
    cfg = load_config(REPO_ROOT / "configs" / "v0.yaml")
    pkg = tomllib.loads((REPO_ROOT / "packages/dalm-scoring/pyproject.toml").read_text(encoding="utf-8"))
    assert pkg["project"]["version"] == cfg["models"]["reranker"]["version"] == scorer.model_version
    assert pkg["project"]["dependencies"] == []  # Backend에 무거운 의존성을 넣지 않는다


def test_rank_shape_order_and_threshold():
    src = photo(0)
    cands = [{"photo_id": "near", **near(src, 1)}, {"photo_id": "far", **photo(2)}, {"photo_id": "self-ish", **near(src, 3, 0.02)}]
    ranked = scorer.rank(src, cands)
    assert [r["photo_id"] for r in ranked][0] == "self-ish"
    for r in ranked:
        assert set(r) == {"photo_id", "final_score", "scores", "explanation_factors", "explanation"}
        assert 0 <= r["final_score"] <= 1 and round(r["final_score"], 5) == r["final_score"]
        assert 2 <= len(r["explanation_factors"]) <= 3 and r["explanation"].endswith(".")
    assert "far" not in [r["photo_id"] for r in ranked]  # 무관한 사진은 scene 하한에서 빠진다
    best = scorer.best_match(src, cands)
    assert best["photo_id"] == "self-ish" and scorer.is_match(best["final_score"])
    assert scorer.best_match(src, [{"photo_id": "far", **photo(2)}]) is None
    # 입력 순서와 상관없이 같은 결과(멱등)
    assert scorer.rank(src, list(reversed(cands))) == ranked


def test_backend_row_format_and_bad_rows():
    """Backend는 벡터를 요소 이름 키·튜플로, 라벨은 DB JSONB 그대로 넘긴다. people 값은 없다."""
    src, cand = photo(0), near(photo(0), 1)
    flat = lambda f: {**{e: tuple(v) for e, v in f["vectors"].items()}, "labels": f["labels"]}
    assert scorer.rank(flat(src), [{"photo_id": "c", **flat(cand)}]) == scorer.rank(src, [{"photo_id": "c", **cand}])

    mock = {"photo_id": "mock", **{e: [0.5] * 8 for e in dalm_scoring.ELEMENTS}, "labels": {"source": ["mock"]}}
    odd = {"photo_id": "odd", **near(src, 4), "labels": {"scene": ["no_such_place"], "objects": ["x"], "source": ["mock"]}}
    nolab = {"photo_id": "nolab", "vectors": near(src, 5)["vectors"], "labels": None}
    ids = [r["photo_id"] for r in scorer.rank(src, [mock, odd, nolab])]
    assert "mock" not in ids and {"odd", "nolab"} <= set(ids)  # 차원이 다른 벡터는 빼고, 이상한 라벨은 무시


def test_explanation_uses_only_common_labels():
    a = photo(0, {"scene": ["alley", "evening"], "objects": ["cat"], "mood": ["calm"]})
    b = near(a, 1)
    b["labels"] = {"scene": ["alley"], "objects": ["umbrella"], "mood": []}
    common = scorer.common_labels(a, b)
    assert common["scene"] == ["alley"] and "evening" not in common["scene"]
    text = scorer.explanation(["scene", "composition"], common)
    assert text == "두 사진 모두 골목을 담고 있고, 구도도 닮았어요."


def test_people_labels_need_people_in_both():
    person = next(c for c in V["object_codes"] if V["entries"][c].get("person"))
    a = photo(0, {"scene": ["park"], "objects": [person], "mood": []})
    b = near(a, 1)
    b["labels"] = {"scene": ["park"], "objects": [], "mood": []}
    assert person not in scorer.common_labels(a, b)["objects"]
    b["labels"]["objects"] = [person]
    assert person in scorer.common_labels(a, b)["objects"]


def test_package_has_no_third_party_imports():
    import ast
    src = (REPO_ROOT / "packages/dalm-scoring/src/dalm_scoring/__init__.py").read_text(encoding="utf-8")
    mods = {n.names[0].name.split(".")[0] for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Import)}
    mods |= {n.module.split(".")[0] for n in ast.walk(ast.parse(src)) if isinstance(n, ast.ImportFrom) and n.module}
    assert mods <= set(sys.stdlib_module_names)
