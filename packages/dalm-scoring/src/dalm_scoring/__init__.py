"""DALM 매칭 후보 점수와 설명 문장. 표준 라이브러리만 쓴다(Backend가 그대로 설치해 쓰도록).

AI 워커의 재정렬(ai.rerank_candidates)과 같은 구현이다. 워커도 이 패키지를 쓰므로 결과가 항상 같다.
가중치·기준·어휘는 함께 들어 있는 scoring.json에 있고, AI 파트가 configs/v0.yaml에서 만들어 버전과 함께 올린다.

    from dalm_scoring import load_scorer

    scorer = load_scorer()
    source = {"vectors": {"scene": [...], "object_action": [...], ...}, "labels": {"scene": [...], ...}}
    ranked = scorer.rank(source, [{"photo_id": "b", "vectors": {...}, "labels": {...}}, ...])
    best = scorer.best_match(source, candidates)   # final_score ≥ match_threshold인 최상위 후보, 없으면 None

특징은 {"vectors": {요소: 벡터}} 대신 요소 이름을 바로 키로 써도 된다({"scene": [...], ..., "labels": {...}}).
벡터 길이가 이 버전의 차원과 다르면(다른 모델·mock 벡터) 그 후보는 점수를 매기지 않고 뺀다.
"""

import json
import math
from importlib import resources
from pathlib import Path

ELEMENTS = ("scene", "object_action", "composition", "color", "mood")

GENERIC_EXPLANATION = {
    "scene": "두 사진이 담은 장면이 닮았어요.",
    "object_action": "두 사진 속 사물의 모습이 닮았어요.",
    "composition": "두 사진의 구도가 닮았어요.",
    "color": "두 사진의 색감이 닮았어요.",
    "mood": "두 사진의 분위기가 닮았어요.",
}

# 두 요소를 한 문장으로 이을 때 문장 안 순서(장면 → 사물 → 분위기 → 구도 → 색감)
_ORDER = ["scene", "object_action", "mood", "composition", "color"]


# ---------------------------------------------------------------- 한국어

def has_batchim(word: str) -> bool:
    ch = word[-1]
    return "가" <= ch <= "힣" and (ord(ch) - ord("가")) % 28 != 0


def josa(word: str, with_batchim: str, without: str) -> str:
    return word + (with_batchim if has_batchim(word) else without)


def _ko(code: str, vocab: dict) -> str:
    return (vocab["entries"].get(code) or vocab["object_groups"][code])["ko"]


def _scene_phrase(codes: list[str], vocab: dict) -> str:
    entries = vocab["entries"]
    by_kind = {entries[c]["kind"]: c for c in codes}
    words = []
    if "weather" in by_kind:
        w = entries[by_kind["weather"]]
        words.append(w["adj"] if ("time" in by_kind or "place" in by_kind) else w["ko"])
    for kind in ("time", "place"):
        if kind in by_kind:
            words.append(_ko(by_kind[kind], vocab))
    return " ".join(words)


def make_explanation(factors: list[str], common: dict, vocab: dict) -> str:
    """닮은 요소(factors, 점수 순) 중 앞의 두 개를 한 문장으로. 장면·사물·분위기는 두 사진의
    공통 라벨(common: scene·objects·mood)이 있을 때만 말하고, 구도·색감은 라벨 없이 말한다.
    공통 라벨이 하나도 없으면 첫 요소의 라벨 없는 문장."""
    entries = vocab["entries"]
    parts: dict[str, str | None] = {}
    for f in factors:
        if f == "scene" and common.get("scene"):
            parts[f] = _scene_phrase(common["scene"], vocab)
        elif f == "object_action" and common.get("objects"):
            parts[f] = _ko(common["objects"][0], vocab)
        elif f == "mood" and common.get("mood"):
            parts[f] = common["mood"][0]
        elif f in ("composition", "color"):
            parts[f] = None
        if len(parts) == 2:
            break
    if not any(parts.values()):  # 라벨로 말할 게 없음
        if set(parts) == {"composition", "color"}:
            return "두 사진의 구도와 색감이 닮았어요."
        return GENERIC_EXPLANATION[factors[0]]

    first, *rest = sorted(parts, key=_ORDER.index)
    w = parts[first]
    if not rest:
        if first == "scene":
            return f"두 사진 모두 {josa(w, '을', '를')} 담고 있어요."
        if first == "object_action":
            return f"두 사진 모두 {josa(w, '이', '가')} 보여요."
        return f"두 사진 모두 {_ko(w, vocab)} 분위기예요."

    head = {"scene": lambda x: f"두 사진 모두 {josa(x, '을', '를')} 담고 있고,",
            "object_action": lambda x: f"두 사진 모두 {josa(x, '이', '가')} 보이고,",
            "mood": lambda x: f"두 사진 모두 분위기가 {entries[x]['conj']},"}[first](w)
    second, x = rest[0], parts[rest[0]]
    tail = {"object_action": lambda: f"{x}도 보여요.",
            "mood": lambda: f"분위기도 {entries[x]['pred']}.",
            "composition": lambda: "구도도 닮았어요.",
            "color": lambda: "색감도 닮았어요."}[second]()
    return f"{head} {tail}"


# ---------------------------------------------------------------- 점수

def soft_score(cos: float, lo: float, hi: float) -> float:
    """코사인 → 0~1. lo(무작위 쌍 중앙값) 이하 0, hi(무작위 쌍 상위 1%)에서 0.9, 그 위로는 1에 점점 가까워진다.
    선형 변환 후 1에서 자르면 후보가 많을 때 상위 후보가 모두 1.0이 돼 재정렬에서 구분되지 않는다."""
    x = max(0.0, (float(cos) - lo) / (hi - lo))
    return 1.0 - 10.0 ** (-x)


def _dot(a, b) -> float:
    return math.fsum(x * y for x, y in zip(a, b))


def _probs(vec) -> list[float]:
    """L2 정규화된 확률 벡터(object_action·mood) → 확률. p/‖p‖의 합으로 나누면 원래 확률이 된다."""
    total = math.fsum(vec)
    return [v / total for v in vec] if total > 0 else list(vec)


def _vec(f: dict, e: str):
    return f["vectors"][e] if "vectors" in f else f[e]


def _labels(f: dict) -> dict:
    lab = f.get("labels") or {}
    return {k: list(lab.get(k) or []) for k in ("scene", "objects", "mood")}


class Scorer:
    def __init__(self, config: dict):
        self.config = config
        v = config["vocab"]
        self.vocab = v
        self._index = {"objects": {c: i for i, c in enumerate(v["object_codes"])},
                       "mood": {c: i for i, c in enumerate(v["mood_codes"])}}

    # 버전·기준
    model_name = property(lambda self: self.config["model_name"])
    model_version = property(lambda self: self.config["model_version"])
    match_threshold = property(lambda self: self.config["match_threshold"])

    def compatible(self, f: dict) -> bool:
        """이 버전의 벡터인지(차원이 같은지). 다른 모델·mock 벡터와는 비교하지 않는다."""
        dims = self.config["encoder"].get("dims")
        try:
            return all(len(_vec(f, e)) == dims[e] for e in ELEMENTS) if dims else True
        except (KeyError, TypeError):
            return False

    def _people(self, f: dict) -> bool:
        """사람이 보이는 사진인지. 워커가 준 값이 없으면(Backend DB) 사람 라벨이 붙었는지로 본다."""
        if f.get("people") is not None:
            return bool(f["people"])
        entries = self.vocab["entries"]
        return any(entries.get(c, {}).get("person") for c in _labels(f)["objects"])

    def element_scores(self, a: dict, b: dict) -> dict:
        ranges = self.config["cosine_range"]
        return {e: round(soft_score(_dot(_vec(a, e), _vec(b, e)), *ranges[e]), 5) for e in ELEMENTS}

    def common_labels(self, a: dict, b: dict) -> dict:
        """설명 문장에 쓸 두 사진의 공통 라벨. 장면은 둘 다 붙은 라벨만, 사물·분위기는 둘 다 붙은 라벨에 더해
        한쪽에만 붙었어도 두 사진 모두 확률이 충분한 라벨(벡터에서 복원)을 쓴다. 공통 정도가 큰 순서."""
        ex = self.config["explanation"]
        entries, groups = self.vocab["entries"], self.vocab["object_groups"]
        la, lb = _labels(a), _labels(b)
        out = {"scene": [c for c in la["scene"] if c in lb["scene"]]}
        both_people = self._people(a) and self._people(b)
        for key, vec, min_p in [("objects", "object_action", ex["object_shared_min"]),
                                ("mood", "mood", ex["mood_shared_min"])]:
            idx = self._index[key]
            pa, pb = _probs(_vec(a, vec)), _probs(_vec(b, vec))
            found = []
            for c in dict.fromkeys(la[key] + lb[key]):
                if c not in idx:
                    continue
                if key == "objects" and entries[c].get("person") and not both_people:
                    continue
                exact = c in la[key] and c in lb[key]
                shared = min(pa[idx[c]], pb[idx[c]])
                if exact or shared >= min_p:
                    found.append((exact, shared, c))
            out[key] = [c for _, _, c in sorted(found, reverse=True)]
            if key == "objects" and not found:
                # 구체적인 공통 사물이 없으면 상위 묶음(음료·동물 등)으로 한 번 더 본다
                labeled = set(la["objects"]) | set(lb["objects"])
                best = None
                for g, e in groups.items():
                    if e.get("person") and not both_people or not labeled & set(e["members"]):
                        continue
                    ids = [idx[m] for m in e["members"]]
                    shared = min(math.fsum(pa[i] for i in ids), math.fsum(pb[i] for i in ids))
                    if shared >= ex["group_shared_min"] and (best is None or shared > best[0]):
                        best = (shared, g)
                if best:
                    out["objects"] = [best[1]]
        return out

    def explanation(self, factors: list[str], common: dict) -> str:
        return make_explanation(factors, common, self.vocab)

    def score(self, a: dict, b: dict) -> dict | None:
        """두 사진의 점수. scene 점수가 하한 미만이거나 벡터가 이 버전과 맞지 않으면 None(후보 제외)."""
        if not (self.compatible(a) and self.compatible(b)):
            return None
        c = self.config
        scores = self.element_scores(a, b)
        if scores["scene"] < c["scene_min"]:
            return None
        w = c["weights"]
        final = sum(w[e] * scores[e] for e in ELEMENTS) / sum(w.values())
        ranked = sorted(ELEMENTS, key=lambda e: scores[e], reverse=True)
        factors = ranked[:2] + [e for e in ranked[2:3] if scores[e] >= c["factor_min_score"]]
        return {"final_score": round(final, 5), "scores": scores, "explanation_factors": factors,
                "explanation": self.explanation(factors, self.common_labels(a, b))}

    def rank(self, source: dict, candidates: list[dict]) -> list[dict]:
        """후보마다 {"photo_id", "final_score", "scores", "explanation_factors", "explanation"}. final_score 내림차순
        (같으면 photo_id 순). 하한 미만·호환되지 않는 후보는 빠진다. 각 후보 dict에는 photo_id가 있어야 한다."""
        out = []
        for cand in candidates:
            s = self.score(source, cand)
            if s is not None:
                out.append({"photo_id": cand["photo_id"], **s})
        out.sort(key=lambda r: (-r["final_score"], str(r["photo_id"])))
        return out

    def best_match(self, source: dict, candidates: list[dict]) -> dict | None:
        """매칭 확정 기준(match_threshold) 이상인 최상위 후보. 없으면 None."""
        ranked = self.rank(source, candidates)
        return ranked[0] if ranked and ranked[0]["final_score"] >= self.match_threshold else None

    def is_match(self, final_score: float) -> bool:
        return final_score >= self.match_threshold


def load_config(path: str | Path | None = None) -> dict:
    if path is not None:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    return json.loads(resources.files(__package__).joinpath("scoring.json").read_text(encoding="utf-8"))


def load_scorer(path: str | Path | None = None) -> Scorer:
    return Scorer(load_config(path))


__all__ = ["ELEMENTS", "Scorer", "load_scorer", "load_config", "make_explanation", "soft_score", "josa",
           "has_batchim", "GENERIC_EXPLANATION"]
