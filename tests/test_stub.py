import copy
import math

import pytest

from dalm_ai import stub
from dalm_ai.config import load_config
from dalm_ai.contracts import CHECKS, ELEMENTS, REJECTION_CHECK, representative_rejection


@pytest.fixture
def cfg():
    return copy.deepcopy(load_config())


def validate_req(photo_id="photo-1", checks=CHECKS):
    return {"job_id": f"job-{photo_id}", "photo_id": photo_id,
            "storage_key": f"users/u/photos/{photo_id}.jpg", "checks": list(checks)}


# ---------------------------------------------------------------- 적합성 검사

def test_validate_passes_by_default(cfg):
    res = stub.validate_photo(validate_req(), cfg)
    assert res["status"] == "PASSED"
    assert res["job_id"] == "job-photo-1"
    assert set(res["scores"]) == {"quality", "safety"}
    assert res["model_name"] == "parallel-validator"
    assert "model_version" in res and "processing_time_ms" in res


def test_validate_is_idempotent(cfg):
    a = stub.validate_photo(validate_req(), cfg)
    b = stub.validate_photo(validate_req(), cfg)
    a.pop("processing_time_ms"), b.pop("processing_time_ms")
    assert a == b


def test_validate_override_rejects_with_one_code(cfg):
    cfg["validate"]["overrides"] = {"photo-1": "TOO_BLURRY"}
    res = stub.validate_photo(validate_req(), cfg)
    assert res == {"job_id": "job-photo-1", "status": "REJECTED", "rejection_code": "TOO_BLURRY",
                   "model_name": "parallel-validator", "model_version": cfg["models"]["validator"]["version"]}


def test_validate_failure_raises_instead_of_rejecting(cfg):
    cfg["validate"]["overrides"] = {"photo-1": "FAIL"}
    with pytest.raises(stub.StubInjectedFailure):
        stub.validate_photo(validate_req(), cfg)


def test_validate_reject_ratio_only_uses_requested_checks(cfg):
    cfg["validate"]["reject_ratio"] = 1.0
    for i in range(50):
        res = stub.validate_photo(validate_req(f"p{i}", checks=["QUALITY"]), cfg)
        assert res["status"] == "REJECTED"
        assert REJECTION_CHECK[res["rejection_code"]] == "QUALITY"


def test_validate_rejects_unknown_check(cfg):
    with pytest.raises(ValueError):
        stub.validate_photo(validate_req(checks=["NOPE"]), cfg)


def test_representative_rejection_priority():
    assert representative_rejection(["TOO_BLURRY", "SCREENSHOT", "QR_OR_BARCODE"]) == "QR_OR_BARCODE"
    assert representative_rejection(["TOO_DARK", "SEXUAL_OR_VIOLENT"]) == "SEXUAL_OR_VIOLENT"
    assert representative_rejection([]) is None


# ---------------------------------------------------------------- 특징 추출

def test_extract_vectors_are_l2_normalized_with_configured_dims(cfg):
    res = stub.extract_features({"photo_id": "photo-1", "storage_key": "k"}, cfg)
    assert set(res["vectors"]) == set(ELEMENTS)
    for e, v in res["vectors"].items():
        assert len(v) == cfg["encoder"]["dims"][e]
        assert math.isclose(math.sqrt(sum(x * x for x in v)), 1.0, rel_tol=1e-9)
    assert set(res["labels"]) == {"scene", "objects", "mood"}
    assert 0 < len(res["ai_title"]) <= 100
    assert res["model_name"] == "parallel-encoder"


def test_extract_is_deterministic_per_photo(cfg):
    a = stub.extract_features({"photo_id": "photo-1"}, cfg)
    assert a == stub.extract_features({"photo_id": "photo-1"}, cfg)
    assert a["vectors"] != stub.extract_features({"photo_id": "photo-2"}, cfg)["vectors"]


def test_extract_failure_override(cfg):
    cfg["extract"]["overrides"] = {"photo-1": "FAIL"}
    with pytest.raises(stub.StubInjectedFailure):
        stub.extract_features({"photo_id": "photo-1"}, cfg)


# ---------------------------------------------------------------- 후보 재정렬

def rerank(cfg, source="src", n=50):
    return stub.rerank_candidates(
        {"source_photo_id": source, "candidate_photo_ids": [f"c{i}" for i in range(n)]}, cfg)


def test_rerank_shape_and_ranges(cfg):
    res = rerank(cfg)
    assert res["source_photo_id"] == "src"
    assert res["model_name"] == "parallel-reranker"
    assert res["match_threshold"] == 0.75
    assert res["candidates"], "기본 설정에서 후보가 하나 이상은 남아야 함"
    finals = [c["final_score"] for c in res["candidates"]]
    assert finals == sorted(finals, reverse=True)
    for c in res["candidates"]:
        assert 0 <= c["final_score"] <= 1
        assert set(c["scores"]) == set(ELEMENTS)
        assert c["scores"]["scene"] >= cfg["rerank"]["scene_min"]
        assert 2 <= len(c["explanation_factors"]) <= 3
        assert set(c["explanation_factors"]) <= set(ELEMENTS)
        assert c["explanation"]


def test_rerank_excludes_low_scene(cfg):
    cfg["rerank"]["scene_min"] = 1.01
    assert rerank(cfg)["candidates"] == []


def test_rerank_is_symmetric(cfg):
    ab = stub.rerank_candidates({"source_photo_id": "a", "candidate_photo_ids": ["b"]}, cfg)
    ba = stub.rerank_candidates({"source_photo_id": "b", "candidate_photo_ids": ["a"]}, cfg)
    scores_of = lambda r: r["candidates"][0]["scores"] if r["candidates"] else None
    assert scores_of(ab) == scores_of(ba)


def test_explanation_mentions_only_common_labels(cfg):
    src_labels = stub.stub_labels("src")
    for c in rerank(cfg, n=200)["candidates"]:
        cand_labels = stub.stub_labels(c["photo_id"])
        for code, ko in stub.LABEL_KO.items():
            if ko in c["explanation"]:
                in_src = any(code in v for v in src_labels.values())
                in_cand = any(code in v for v in cand_labels.values())
                assert in_src and in_cand, (c["explanation"], code)


# ---------------------------------------------------------------- Celery 등록

def test_celery_tasks_registered_with_contract_names():
    from dalm_ai import tasks  # noqa: F401
    from dalm_ai.celery_app import app, config

    for name in config["celery"]["task_names"].values():
        assert name in app.tasks
    res = app.tasks["ai.extract_features"].apply(args=[{"photo_id": "photo-1"}]).get()
    assert res["photo_id"] == "photo-1"
