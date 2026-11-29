"""모델 v0로 작업 3종을 처리한다. 함수 시그니처는 dalm_ai.stub과 같다.

예외(이미지 없음, 특징 없음, 백본 오류)는 거절로 바꾸지 않고 그대로 올린다 → Backend 재시도.
"""

import logging
import time
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
from PIL import Image

from dalm_ai.contracts import CHECKS, ELEMENTS, representative_rejection
from dalm_ai.model import features as F
from dalm_ai.model.image_io import load_image
from dalm_ai.model.text import Vocab, make_explanation, make_title

log = logging.getLogger(__name__)


CONTENT_CHECKS = ("SCREENSHOT", "TEXT_DOMINANT", "ADVERTISEMENT", "SENSITIVE_INFORMATION")


class ValidatorHead:
    """CLIP 이미지 임베딩 위 선형 분류기(scripts/train_validator_head.py로 학습). 백본은 고정."""

    def __init__(self, W: np.ndarray, b: np.ndarray, classes: list[str], threshold: float, blend: float = 1.0):
        self.W, self.b, self.classes, self.threshold, self.blend = W, b, classes, threshold, blend
        self.reject_classes = [c for c in classes if c != "PASSED"]

    @classmethod
    def load(cls, hcfg: dict) -> "ValidatorHead":
        from dalm_ai.config import REPO_ROOT
        z = np.load(REPO_ROOT / hcfg["path"])
        return cls(z["W"], z["b"], [str(c) for c in z["classes"]], float(hcfg["threshold"]),
                   float(hcfg.get("blend", 1.0)))

    def probs(self, emb: np.ndarray) -> dict[str, float]:
        z = self.W @ np.asarray(emb, dtype=np.float32) + self.b
        e = np.exp(z - z.max())
        return {c: float(p) for c, p in zip(self.classes, e / e.sum())}


class FeaturesNotFound(LookupError):
    """재정렬 기준 사진의 특징이 없다(추출 전이거나 만료)."""


@dataclass
class Photo:
    img: Image.Image
    rgb: np.ndarray
    clip: np.ndarray


def _require(payload: dict, *keys: str) -> None:
    missing = [k for k in keys if k not in payload]
    if missing:
        raise ValueError(f"필수 필드 누락: {missing}")


def _model(cfg: dict, key: str) -> dict:
    m = cfg["models"][key]
    return {"model_name": m["name"], "model_version": m["version"]}


class Engine:
    def __init__(self, cfg: dict, backbones=None, store=None):
        if backbones is None:
            from dalm_ai.model.backbones import Backbones
            backbones = Backbones(cfg)
        if store is None:
            from dalm_ai.model.store import make_store
            store = make_store(cfg)
        self.cfg = cfg
        self.bb = backbones
        self.store = store
        self.vocab = Vocab(cfg["encoder"]["vocab"])
        self.head = ValidatorHead.load(cfg["validator"]["head"]) if cfg["validator"].get("head") else None
        self._cache: OrderedDict[str, Photo] = OrderedDict()

    # ------------------------------------------------------------ 공유 분석

    def photo(self, photo_id: str, storage_key: str) -> Photo:
        """사진당 읽기·CLIP 추론 1회를 검사와 추출이 공유한다."""
        key = f"{photo_id}\x1f{storage_key}"
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        img = load_image(storage_key, self.cfg)
        img.thumbnail((self.cfg["runtime"]["max_side"],) * 2, Image.BICUBIC)
        photo = Photo(img=img, rgb=np.asarray(img), clip=self.bb.clip_image(img))
        self._cache[key] = photo
        while len(self._cache) > self.cfg["runtime"]["cache_size"]:
            self._cache.popitem(last=False)
        return photo

    # ------------------------------------------------------------ 적합성 검사

    def check(self, photo: Photo, checks: list[str]) -> tuple[list[str], dict, dict]:
        """(걸린 거절 코드, 계약 scores, 임계값 보정용 원시 점수)"""
        vcfg = self.cfg["validator"]
        codes, scores, raw = [], {}, {}

        if "QUALITY" in checks:
            stats = F.quality_stats(photo.rgb, vcfg["quality"])
            raw.update(stats)
            codes += F.quality_rejections(stats, vcfg["quality"])
            scores["quality"] = F.quality_score(stats, vcfg["quality"])

        # 너무 어두워 내용이 안 보이는 사진은 CLIP 내용 판정을 믿을 수 없다 → 건너뜀(NSFW 분류기는 유지)
        visible = "TOO_DARK" not in codes
        zs = self.content_probs(photo) if visible else {}
        raw.update({k.lower(): v for k, v in zs.items()})
        content = [c for c in CONTENT_CHECKS if c in checks]
        if self.head is not None:
            # 헤드가 맡는 항목(스크린샷·텍스트·광고)은 헤드 확률과 zero-shot 확률을 섞어 판정한다.
            # 헤드는 학습 데이터에서 본 생김새에, zero-shot은 "인쇄된 글자 페이지" 같은 개념에 강해 서로 보완한다.
            hp = self.head.probs(photo.clip) if visible else {}
            a = self.head.blend
            mix = {c: a * hp.get(c, 0.0) + (1 - a) * zs.get(c, 0.0) for c in self.head.reject_classes}
            raw.update({f"head_{c.lower()}": v for c, v in hp.items()})
            raw.update({f"mix_{c.lower()}": v for c, v in mix.items()})
            asked = [c for c in self.head.reject_classes if c in content]
            if asked:
                best = max(asked, key=lambda c: mix[c])
                if mix[best] >= self.head.threshold:
                    codes.append(best)
            zs_checks = [c for c in content if c not in self.head.reject_classes]
        else:
            zs_checks = content
        for check in zs_checks:
            if zs.get(check, 0.0) >= vcfg["zero_shot"][check]["threshold"]:
                codes.append(check)
        if self.head is None:
            # 앱 화면이 스크린샷·광고로 나뉘어 둘 다 임계값 아래인 경우처럼 확률이 갈라지면, 합으로 한 번 더 본다.
            content_sum = sum(zs.get(c, 0.0) for c in content)
            raw["content_sum"] = content_sum
            if content and not set(codes) & set(content) and content_sum >= vcfg["content_sum_threshold"]:
                codes.append(max(content, key=lambda c: zs.get(c, 0.0)))

        if "QR_BARCODE" in checks:
            ccfg = vcfg["code"]
            found = F.detect_codes(photo.rgb)
            raw.update(found)
            clip_code = zs.get("QR_CODE", 0.0)
            if ((found["qr_decoded"] and found["qr_area"] >= ccfg["qr_min_area"])
                    or (found["barcode_decoded"] and clip_code >= ccfg["barcode_clip_confirm"])
                    or clip_code >= ccfg["clip_only"]):
                codes.append("QR_OR_BARCODE")

        if "SAFETY" in checks:
            nsfw = self.bb.nsfw_prob(photo.img)
            violence = zs.get("VIOLENCE", 0.0)
            raw["nsfw"] = nsfw
            if nsfw >= vcfg["safety"]["nsfw_threshold"] or violence >= vcfg["zero_shot"]["VIOLENCE"]["threshold"]:
                codes.append("SEXUAL_OR_VIOLENT")
            scores["safety"] = round(1.0 - max(nsfw, violence), 4)

        return codes, scores, raw

    def content_probs(self, photo: Photo) -> dict[str, float]:
        """모든 검사 프롬프트와 일상 프롬프트를 한 softmax에서 경쟁시킨 뒤 항목별 확률 합."""
        groups = self.cfg["validator"]["zero_shot"]
        prompts, spans = [], {}
        for name, g in groups.items():
            spans[name] = (len(prompts), len(prompts) + len(g["prompts"]))
            prompts += g["prompts"]
        everyday = (list(self.cfg["validator"]["negatives"])
                    + list(self.vocab.place_prompts()) + list(self.vocab.object_prompts()))
        probs = self.bb.zero_shot(photo.clip, tuple(prompts + everyday), 100.0)
        return {name: float(probs[a:b].sum()) for name, (a, b) in spans.items()}

    def validate_photo(self, payload: dict) -> dict:
        started = time.perf_counter()
        _require(payload, "job_id", "photo_id", "storage_key", "checks")
        checks = payload["checks"]
        unknown = set(checks) - set(CHECKS)
        if unknown:
            raise ValueError(f"알 수 없는 검사 항목: {sorted(unknown)}")

        photo = self.photo(payload["photo_id"], payload["storage_key"])
        codes, scores, raw = self.check(photo, checks)
        log.info("validate photo_id=%s codes=%s raw=%s", payload["photo_id"], codes, raw)

        code = representative_rejection(codes)
        if code:
            return {"job_id": payload["job_id"], "status": "REJECTED", "rejection_code": code,
                    **_model(self.cfg, "validator")}
        return {"job_id": payload["job_id"], "status": "PASSED", "scores": scores,
                **_model(self.cfg, "validator"),
                "processing_time_ms": round((time.perf_counter() - started) * 1000)}

    # ------------------------------------------------------------ 특징 추출

    def encode(self, photo: Photo) -> tuple[dict, dict, dict]:
        """(요소별 벡터, 라벨, 내부 정보 {"people": 사람이 보이는지})"""
        ecfg = self.cfg["encoder"]
        lcfg = ecfg["labels"]
        v = self.vocab
        bb = self.bb

        obj_p = bb.zero_shot(photo.clip, v.object_prompts(), ecfg["object_temperature"])
        mood_p = bb.zero_shot(photo.clip, v.mood_prompts(), ecfg["mood_temperature"])
        attn = bb.dino_attention(photo.img, ecfg["composition"]["dino_width"])
        vectors = {
            "scene": F.l2n(bb.scene_image(photo.img, photo.clip)),
            "object_action": F.l2n(obj_p),
            "composition": F.composition_vector(attn, photo.rgb, ecfg["composition"]),
            "color": F.color_vector(photo.rgb, ecfg["color"]),
            "mood": F.l2n(mood_p),
        }

        t = ecfg["scene_temperature"]
        scene = []
        for group, prompts, min_p in [(v.places, v.place_prompts(), lcfg["place_min"]),
                                      (v.times, v.time_prompts(), lcfg["time_min"]),
                                      (v.weathers, v.weather_prompts(), lcfg["weather_min"])]:
            p = bb.zero_shot(photo.clip, prompts, t)
            i = int(p.argmax())
            code = list(group)[i]
            if p[i] >= min_p and group[code].get("label", True):
                scene.append(code)

        # 사람이 없는 사진(동물 무리 등)에 "사람들·식사하는 모습" 같은 라벨이 붙지 않게 따로 확인한다
        pcfg = ecfg["people"]
        pp = bb.zero_shot(photo.clip, tuple(pcfg["prompts"]), t)
        people = bool(pp[0] >= pcfg["min"] and pp[0] >= pp[pcfg["animal"]])
        objects = [c for c in _top(list(v.objects), obj_p, lcfg["object_min"], lcfg["object_max"] + 2)
                   if people or not v.objects[c].get("person")]
        # 회·고기 사진에 "물고기·가축"처럼, 함께 붙으면 어색한 라벨은 뺀다(vocab not_with)
        objects = [c for c in objects if not set(v.objects[c].get("not_with", [])) & set(objects)][:lcfg["object_max"]]
        labels = {
            "scene": scene,
            "objects": objects,
            "mood": _top(list(v.moods), mood_p, lcfg["mood_min"], lcfg["mood_max"]),
        }
        return vectors, labels, {"people": people}

    def extract_features(self, payload: dict) -> dict:
        _require(payload, "photo_id", "storage_key")
        photo_id = payload["photo_id"]
        vectors, labels, info = self.encode(self.photo(photo_id, payload["storage_key"]))
        vectors = {e: [float(x) for x in vectors[e]] for e in ELEMENTS}
        # pgvector 컬럼 차원과 다르면 저장이 실패하므로 설정 실수를 여기서 막는다
        dims = self.cfg["encoder"].get("dims")
        if dims and any(len(vectors[e]) != dims[e] for e in ELEMENTS):
            raise RuntimeError(f"벡터 차원 불일치: { {e: len(vectors[e]) for e in ELEMENTS} } != {dims}")
        self.store.put(photo_id, {"vectors": vectors, "labels": labels, "people": info["people"]})
        return {
            "photo_id": photo_id,
            "ai_title": make_title(photo_id, labels, self.vocab),
            "vectors": vectors,
            "labels": labels,
            **_model(self.cfg, "encoder"),
        }

    # ------------------------------------------------------------ 후보 재정렬

    def element_scores(self, a: dict, b: dict) -> dict:
        ranges = self.cfg["reranker"]["cosine_range"]
        return {e: round(soft_score(float(np.dot(a["vectors"][e], b["vectors"][e])), *ranges[e]), 5)
                for e in ELEMENTS}

    def common_labels(self, a: dict, b: dict) -> dict:
        """설명 문장에 쓸 두 사진의 공통 라벨. 장면은 둘 다 붙은 라벨만, 사물·분위기는 둘 다 붙은 라벨에 더해
        한쪽에만 붙었어도 두 사진 모두 확률이 충분한 라벨(벡터에서 복원)을 쓴다. 공통 정도가 큰 순서."""
        ex = self.cfg["reranker"]["explanation"]
        v = self.vocab
        out = {"scene": [c for c in a["labels"]["scene"] if c in b["labels"]["scene"]]}
        both_people = a.get("people", True) and b.get("people", True)
        for key, vec, codes, min_p in [("objects", "object_action", list(v.objects), ex["object_shared_min"]),
                                       ("mood", "mood", list(v.moods), ex["mood_shared_min"])]:
            pa, pb = _probs(a["vectors"][vec]), _probs(b["vectors"][vec])
            found = []
            for c in dict.fromkeys(a["labels"][key] + b["labels"][key]):
                if key == "objects" and v.entry[c].get("person") and not both_people:
                    continue
                exact = c in a["labels"][key] and c in b["labels"][key]
                shared = min(pa[codes.index(c)], pb[codes.index(c)])
                if exact or shared >= min_p:
                    found.append((exact, shared, c))
            out[key] = [c for _, _, c in sorted(found, reverse=True)]
            if key == "objects" and not found:
                # 구체적인 공통 사물이 없으면 상위 묶음(음료·동물 등)으로 한 번 더 본다
                labeled = set(a["labels"]["objects"]) | set(b["labels"]["objects"])
                best = None
                for g, e in v.object_groups.items():
                    if e.get("person") and not both_people or not labeled & set(e["members"]):
                        continue
                    idx = [codes.index(m) for m in e["members"]]
                    shared = min(pa[idx].sum(), pb[idx].sum())
                    if shared >= ex["group_shared_min"] and (best is None or shared > best[0]):
                        best = (shared, g)
                if best:
                    out["objects"] = [best[1]]
        return out

    def rerank_candidates(self, payload: dict) -> dict:
        _require(payload, "source_photo_id", "candidate_photo_ids")
        rcfg = self.cfg["reranker"]
        source_id = payload["source_photo_id"]
        source = self.store.get(source_id)
        if source is None:
            raise FeaturesNotFound(f"기준 사진 특징 없음: {source_id}")

        weights = rcfg["weights"]
        candidates = []
        for cand_id in payload["candidate_photo_ids"]:
            cand = self.store.get(cand_id)
            if cand is None:
                log.warning("후보 특징 없음, 제외: %s", cand_id)
                continue
            scores = self.element_scores(source, cand)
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
                "explanation": make_explanation(factors, self.common_labels(source, cand), self.vocab),
            })

        candidates.sort(key=lambda c: c["final_score"], reverse=True)
        return {"source_photo_id": source_id, "candidates": candidates, **_model(self.cfg, "reranker")}


def soft_score(cos, lo: float, hi: float):
    """코사인 → 0~1. lo(무작위 쌍 중앙값) 이하 0, hi(무작위 쌍 상위 1%)에서 0.9, 그 위로는 1에 점점 가까워진다.
    선형 변환 후 1에서 자르면 후보가 많을 때 상위 후보가 모두 1.0이 돼 재정렬에서 구분되지 않는다."""
    x = np.maximum(0.0, (np.asarray(cos, dtype=np.float64) - lo) / (hi - lo))
    return 1.0 - 10.0 ** (-x)


def _probs(vec) -> np.ndarray:
    """L2 정규화된 확률 벡터(object_action·mood) → 확률. p/‖p‖의 합으로 나누면 원래 확률이 된다."""
    v = np.asarray(vec, dtype=np.float64)
    total = v.sum()
    return v / total if total > 0 else v


def _top(codes: list[str], probs: np.ndarray, min_p: float, k: int) -> list[str]:
    order = np.argsort(-probs)[:k]
    return [codes[i] for i in order if probs[i] >= min_p]


# ---------------------------------------------------------------- 작업 진입점

_engine: Engine | None = None


def engine(cfg: dict) -> Engine:
    global _engine
    if _engine is None:
        _engine = Engine(cfg)
    return _engine


def validate_photo(payload: dict, cfg: dict) -> dict:
    return engine(cfg).validate_photo(payload)


def extract_features(payload: dict, cfg: dict) -> dict:
    return engine(cfg).extract_features(payload)


def rerank_candidates(payload: dict, cfg: dict) -> dict:
    return engine(cfg).rerank_candidates(payload)
