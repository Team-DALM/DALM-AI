"""계약 형식의 결정적 가짜 응답.

모든 값은 photo_id(재정렬은 정렬한 사진 쌍)의 해시에서 나오므로 같은 요청에는 같은 결과를 낸다.
실제 모델이 들어오면 이 모듈은 Backend 연동 테스트용으로만 남긴다.
"""

import hashlib
import math
import random
import time

from dalm_ai.contracts import CHECKS, ELEMENTS, REJECTION_CHECK, REJECTION_PRIORITY


class StubInjectedFailure(RuntimeError):
    """설정으로 주입한 장애. 거절이 아니라 작업 실패로 올라가야 한다."""


# 라벨 어휘의 일부(코드: 한국어 표기). 코드는 실제 모델 어휘(configs/vocab_v0.yaml)와 같다.
PLACES = {"alley": "골목", "street": "거리", "cafe": "카페", "park": "공원", "beach": "바닷가", "room": "방"}
TIMES = {"morning": "아침", "daytime": "한낮", "evening": "저녁", "night": "밤"}
OBJECTS = {
    "umbrella": "우산", "road": "도로", "coffee": "커피", "tree": "나무", "cat": "고양이",
    "bicycle": "자전거", "window": "창문", "flower": "꽃", "bench": "벤치", "streetlight": "가로등",
}
MOODS = {"calm": "차분한", "warm": "따뜻한", "lonely": "쓸쓸한", "lively": "활기찬", "nostalgic": "그리운"}
LABEL_KO = {**PLACES, **TIMES, **OBJECTS, **MOODS}

GENERIC_EXPLANATION = {
    "scene": "두 사진이 담은 장면이 닮았어요.",
    "object_action": "두 사진 속 사물의 모습이 닮았어요.",
    "composition": "두 사진의 구도가 닮았어요.",
    "color": "두 사진의 색감이 닮았어요.",
    "mood": "두 사진의 분위기가 닮았어요.",
}


# ---------------------------------------------------------------- 공통

def _rng(*parts: str) -> random.Random:
    digest = hashlib.sha256("\x1f".join(parts).encode()).digest()
    return random.Random(int.from_bytes(digest[:8], "big"))


def _unit(*parts: str) -> float:
    return _rng(*parts).random()


def _require(payload: dict, *keys: str) -> None:
    missing = [k for k in keys if k not in payload]
    if missing:
        raise ValueError(f"필수 필드 누락: {missing}")


def _sleep(ms: int) -> None:
    if ms:
        time.sleep(ms / 1000)


def _model(cfg: dict, key: str) -> dict:
    m = cfg["models"][key]
    return {"model_name": m["name"], "model_version": m["version"]}


def _has_batchim(word: str) -> bool:
    ch = word[-1]
    return "가" <= ch <= "힣" and (ord(ch) - ord("가")) % 28 != 0


# ---------------------------------------------------------------- 적합성 검사

def validate_photo(payload: dict, cfg: dict) -> dict:
    started = time.perf_counter()
    _require(payload, "job_id", "photo_id", "storage_key", "checks")
    checks = payload["checks"]
    unknown = set(checks) - set(CHECKS)
    if unknown:
        raise ValueError(f"알 수 없는 검사 항목: {sorted(unknown)}")

    vcfg = cfg["validate"]
    photo_id = payload["photo_id"]
    _sleep(vcfg["delay_ms"])

    outcome = vcfg["overrides"].get(photo_id)
    if outcome is None:
        if _unit(photo_id, "validate.fail") < vcfg["fail_ratio"]:
            outcome = "FAIL"
        elif _unit(photo_id, "validate.reject") < vcfg["reject_ratio"]:
            candidates = [c for c in REJECTION_PRIORITY if REJECTION_CHECK[c] in checks]
            outcome = _rng(photo_id, "validate.code").choice(candidates) if candidates else "PASS"
        else:
            outcome = "PASS"

    if outcome == "FAIL":
        raise StubInjectedFailure(f"주입된 적합성 검사 장애: photo_id={photo_id}")

    if outcome != "PASS":
        if outcome not in REJECTION_CHECK:
            raise ValueError(f"잘못된 override 값: {outcome}")
        return {
            "job_id": payload["job_id"],
            "status": "REJECTED",
            "rejection_code": outcome,
            **_model(cfg, "validator"),
        }

    rng = _rng(photo_id, "validate.scores")
    scores = {}
    if "QUALITY" in checks:
        scores["quality"] = round(rng.uniform(0.75, 0.99), 2)
    if "SAFETY" in checks:
        scores["safety"] = round(rng.uniform(0.95, 0.999), 3)
    return {
        "job_id": payload["job_id"],
        "status": "PASSED",
        "scores": scores,
        **_model(cfg, "validator"),
        "processing_time_ms": round((time.perf_counter() - started) * 1000),
    }


# ---------------------------------------------------------------- 특징 추출

def stub_labels(photo_id: str) -> dict:
    rng = _rng(photo_id, "labels")
    return {
        "scene": [rng.choice(list(PLACES)), rng.choice(list(TIMES))],
        "objects": rng.sample(list(OBJECTS), 2),
        "mood": [rng.choice(list(MOODS))],
    }


def stub_vector(photo_id: str, element: str, dim: int) -> list[float]:
    rng = _rng(photo_id, "vector", element)
    v = [rng.gauss(0.0, 1.0) for _ in range(dim)]
    norm = math.sqrt(sum(x * x for x in v))
    return [x / norm for x in v]


def extract_features(payload: dict, cfg: dict) -> dict:
    _require(payload, "photo_id")
    ecfg = cfg["extract"]
    photo_id = payload["photo_id"]
    _sleep(ecfg["delay_ms"])

    forced = ecfg["overrides"].get(photo_id)
    if forced == "FAIL" or (forced is None and _unit(photo_id, "extract.fail") < ecfg["fail_ratio"]):
        raise StubInjectedFailure(f"주입된 특징 추출 장애: photo_id={photo_id}")

    labels = stub_labels(photo_id)
    place, when = labels["scene"]
    title = f"{TIMES[when]} {PLACES[place]}의 {OBJECTS[labels['objects'][0]]}"
    dims = cfg["encoder"]["dims"]
    return {
        "photo_id": photo_id,
        "ai_title": title,
        "ai_title_translations": None,  # 스텁 제목은 템플릿이라 번역 없음(Backend는 한국어 제목을 쓴다)
        "vectors": {e: stub_vector(photo_id, e, dims[e]) for e in ELEMENTS},
        "labels": labels,
        "attributes": {"warm_light": round(_unit(photo_id, "warm_light"), 3)},
        **_model(cfg, "encoder"),
    }


# ---------------------------------------------------------------- 후보 재정렬

def _pair_scores(a: str, b: str, lo: float, hi: float) -> dict:
    x, y = sorted((a, b))  # 대칭: A→B와 B→A가 같은 점수
    return {e: round(lo + _unit(x, y, "pair", e) * (hi - lo), 5) for e in ELEMENTS}


def _explanation(factors: list[str], src: dict, cand: dict) -> str:
    """두 사진의 공통 라벨만 사용한다. 공통 라벨이 없으면 라벨 없는 문장."""
    for factor in factors:
        if factor == "scene":
            common = [l for l in src["scene"] if l in cand["scene"]]
            if common:
                # 시간대 → 장소 순으로 읽히게
                common.sort(key=lambda l: l not in TIMES)
                words = " ".join(LABEL_KO[l] for l in common)
                return f"두 사진 모두 {words}{'을' if _has_batchim(words) else '를'} 담고 있어요."
        elif factor == "object_action":
            common = [l for l in src["objects"] if l in cand["objects"]]
            if common:
                word = LABEL_KO[common[0]]
                return f"두 사진 모두 {word}{'이' if _has_batchim(word) else '가'} 보여요."
        elif factor == "mood":
            common = [l for l in src["mood"] if l in cand["mood"]]
            if common:
                return f"두 사진 모두 {LABEL_KO[common[0]]} 분위기예요."
    return GENERIC_EXPLANATION[factors[0]]


def rerank_candidates(payload: dict, cfg: dict) -> dict:
    _require(payload, "source_photo_id", "candidate_photo_ids")
    rcfg = cfg["rerank"]
    source = payload["source_photo_id"]
    _sleep(rcfg["delay_ms"])

    weights = rcfg["weights"]
    lo, hi = rcfg["score_range"]
    src_labels = stub_labels(source)

    candidates = []
    for cand_id in payload["candidate_photo_ids"]:
        scores = _pair_scores(source, cand_id, lo, hi)
        if scores["scene"] < rcfg["scene_min"]:
            continue
        final = sum(weights[e] * scores[e] for e in ELEMENTS) / sum(weights.values())
        ranked = sorted(ELEMENTS, key=lambda e: scores[e], reverse=True)
        factors = ranked[:2] + [e for e in ranked[2:3] if scores[e] >= rcfg["factor_min_score"]]
        candidates.append({
            "photo_id": cand_id,
            "final_score": round(final, 5),
            "scores": scores,
            "explanation_factors": factors,
            "explanation": _explanation(factors, src_labels, stub_labels(cand_id)),
        })

    candidates.sort(key=lambda c: c["final_score"], reverse=True)
    return {
        "source_photo_id": source,
        "candidates": candidates,
        "match_threshold": rcfg["match_threshold"],
        **_model(cfg, "reranker"),
    }


# ---------------------------------------------------------------- 엽서 번역

def translate_postcard(payload: dict, cfg: dict) -> dict:
    """가짜 번역: 글자로 원문 언어를 짐작하고(한글 → ko, 가나·한자 → ja, 그 밖 → en) 나머지 언어에 표시를 붙인 원문.
    외부 호출 없음. 실제 번역 규칙은 dalm_ai.translate."""
    from dalm_ai.i18n import HANGUL, KANA_KANJI

    _require(payload, "postcard_id", "content")
    content = str(payload["content"]).strip()
    source = "ko" if HANGUL.search(content) else "ja" if KANA_KANJI.search(content) else "en"
    return {
        "postcard_id": str(payload["postcard_id"]),
        "source_language": source,
        "translations": {lang: f"[{lang}] {content}" for lang in ("ko", "en", "ja") if lang != source},
        "llm_model": None,
        **_model(cfg, "translator"),
    }
