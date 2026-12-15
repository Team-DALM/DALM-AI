"""닮은 이유 문장(ai.explain_match): 매칭이 확정된 두 사진을 VLM(Gemini)에 보내 한 문장을 받는다.

재정렬 응답의 explanation(템플릿 문장)은 그대로 두고, Backend가 매칭을 확정한 뒤 이 작업을 따로 부른다.
어떤 이유로든 VLM 문장을 못 받으면 예외를 올리지 않고 템플릿 문장을 돌려준다(source: TEMPLATE, fallback_reason).
매칭이 이 작업 때문에 멈추는 일은 없다.

- 꺼짐(explainer.enabled false, 스텁 기본값), 키 없음(GEMINI_API_KEY), 하루 상한 초과 → 호출하지 않음
- 시간 초과, 오류, 응답 검사 실패 → 템플릿
- 사실 확인(explainer.verify): 문장이 말하는 공통점이 두 사진 모두에 보이는지 한 번 더 묻고, 아니면 요소 문장
  ("두 사진의 색감이 닮았어요.")으로 대체(fallback_reason: unverified). 템플릿도 라벨이 틀리면 틀릴 수 있어 요소 문장을 쓴다
- VLM 문장은 두 사진 쌍(순서 무관)마다 저장해 다시 부르지 않는다(같은 쌍 재요청은 같은 결과)
- 영어·일본어 문장(explanation_translations)은 한국어와 같은 호출에서 함께 받는다(지시문 v5부터). 사실 확인은 한국어
  문장으로 하고, 영어·일본어는 언어별 검사를 통과한 것만 남긴다(재시도 없음). source가 TEMPLATE이면 번역은 항상 None.
  번역은 한국어 문장과 함께 저장해 캐시에서 꺼내도 따라온다
"""

import datetime as dt
import io
import json
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path

import yaml
from PIL import Image

from dalm_ai import i18n
from dalm_ai.config import REPO_ROOT
from dalm_ai.model.image_io import load_image
from dalm_ai.model.store import MemoryFeatureStore, RedisFeatureStore, store_backend
from dalm_ai.model.text import GENERIC_EXPLANATION

log = logging.getLogger(__name__)

FACTOR_KO = {"scene": "장면", "object_action": "사물", "composition": "구도", "color": "색감", "mood": "분위기"}
DEFAULT_TEMPLATE = "두 사진이 담은 장면이 닮았어요."
REQUIRED = ("match_id", "source_photo_id", "candidate_photo_id")
# 사진은 storage_key(로컬·Celery) 또는 source_image/candidate_image(HTTP 워커가 image_url에서 받아 둔 PIL 이미지)


# ---------------------------------------------------------------- 저장·상한

class MemoryCounter:
    def __init__(self):
        self._n: dict[str, int] = {}

    def incr(self, key: str) -> int:
        self._n[key] = self._n.get(key, 0) + 1
        return self._n[key]


class RedisCounter:
    def __init__(self, client):
        self._r = client

    def incr(self, key: str) -> int:
        n = int(self._r.incr(key))
        if n == 1:
            self._r.expire(key, 2 * 24 * 3600)
        return n


_state: dict = {}


def cache_namespace(cfg: dict) -> str:
    """문장 캐시 키 공간: explainer 이름·major.minor 버전·지시문 파일 이름. 지시문이 바뀌면(번역이 없는 v4 문장 등)
    옛 캐시를 읽지 않는다."""
    m = cfg["models"]["explainer"]
    return (f"dalm:explain:{m['name']}:v{'.'.join(m['version'].split('.')[:2])}"
            f":{Path(cfg['explainer']['prompt']).stem}")


def _cache_and_counter(cfg: dict):
    """특징 저장소와 같은 Redis(또는 메모리)를 쓴다. 키 공간은 cache_namespace."""
    if "cache" not in _state:
        if store_backend(cfg) == "redis":
            import redis
            client = redis.Redis.from_url(os.environ.get("DALM_FEATURE_STORE_URL", "redis://localhost:6379/2"))
            ns = cache_namespace(cfg)
            _state["cache"] = RedisFeatureStore("unused", ns, cfg["explainer"]["cache_ttl_s"], client=client)
            _state["counter"] = RedisCounter(client)
        else:
            _state["cache"], _state["counter"] = MemoryFeatureStore(), MemoryCounter()
    return _state["cache"], _state["counter"]


def _prompt(cfg: dict, path: str | None = None) -> dict:
    path = Path(path or cfg["explainer"]["prompt"])
    path = path if path.is_absolute() else REPO_ROOT / path
    key = f"prompt:{path}"
    if key not in _state:
        with path.open(encoding="utf-8") as f:
            _state[key] = yaml.safe_load(f)
    return _state[key]


# ---------------------------------------------------------------- 템플릿(대체 문장)과 공통 라벨

def _vocab(cfg: dict, engine):
    """라벨 코드 → 한국어. 엔진이 없어도(스텁) 설정의 어휘 파일로."""
    if engine is not None:
        return engine.vocab
    path = cfg.get("encoder", {}).get("vocab") or cfg.get("summary", {}).get("vocab")
    if not path:
        return None
    if f"vocab:{path}" not in _state:
        from dalm_ai.model.text import Vocab
        _state[f"vocab:{path}"] = Vocab(path)
    return _state[f"vocab:{path}"]


def _template_and_hints(payload: dict, engine, cfg: dict | None = None) -> tuple[str, dict]:
    """대체할 템플릿 문장과 VLM에 줄 참고 공통점. 재정렬 결과를 Backend가 넘겨주면 그걸 쓰고,
    아니면(모델 모드에서) 워커 특징 저장소로 다시 만든다."""
    factors = list(payload.get("explanation_factors") or [])
    hints = {"scene": "없음", "objects": "없음", "mood": "없음",
             "factors": ", ".join(FACTOR_KO.get(f, f) for f in factors) or "없음"}
    text = payload.get("explanation")

    a = b = None
    if engine is not None:
        a, b = engine.store.get(payload["source_photo_id"]), engine.store.get(payload["candidate_photo_id"])
    if not (a and b) and payload.get("source_labels") and payload.get("candidate_labels"):
        # 워커 특징 저장소에 없으면(재시작·다른 워커) Backend가 넘긴 DB 라벨의 교집합을 참고로 준다
        la, lb = payload["source_labels"], payload["candidate_labels"]
        vocab = _vocab(cfg or {}, engine)
        name = (lambda c: vocab.ko(c) if c in vocab.entry else c) if vocab else (lambda c: c)
        for k, src in (("scene", "scene"), ("objects", "objects"), ("mood", "mood")):
            common = [c for c in (la.get(src) or []) if c in (lb.get(src) or [])]
            hints[k] = ", ".join(name(c) for c in common) or "없음"
    if a and b:
        v = engine.vocab
        common = engine.common_labels(a, b)
        hints.update({k: ", ".join(v.ko(c) for c in common[src]) or "없음"
                      for k, src in (("scene", "scene"), ("objects", "objects"), ("mood", "mood"))})
        if not factors or not text:
            from dalm_ai.model.text import make_explanation
            scores = engine.element_scores(a, b)
            factors = factors or sorted(scores, key=lambda e: scores[e], reverse=True)[:2]
            hints["factors"] = ", ".join(FACTOR_KO[f] for f in factors)
            text = text or make_explanation(factors, common, v)
    if not text:
        text = GENERIC_EXPLANATION.get(factors[0], DEFAULT_TEMPLATE) if factors else DEFAULT_TEMPLATE
    return text, hints


# ---------------------------------------------------------------- VLM 호출

def _jpeg(src, cfg: dict) -> bytes:
    """src: storage_key(로컬) 또는 이미 받아 둔 PIL 이미지."""
    img = src.copy() if isinstance(src, Image.Image) else load_image(src, cfg)
    side = cfg["explainer"]["image_side"]
    img.thumbnail((side, side), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def _client(cfg: dict):
    key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not key:
        return None
    if "client" not in _state:
        from google import genai
        _state["client"] = genai.Client(api_key=key)
    return _state["client"]


def _ask(client, cfg: dict, images: list[bytes], hints: dict) -> tuple[dict, dict]:
    """(응답 JSON, 토큰 수). JSON이 아니거나 최대 출력 토큰에서 잘리면 i18n.BadReply."""
    from google.genai import types
    ecfg, p = cfg["explainer"], _prompt(cfg)
    contents = [types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in images]
    contents.append(p["user"].format(**hints))
    r = client.models.generate_content(model=ecfg["model"], contents=contents, config=types.GenerateContentConfig(
        system_instruction=p["system"], temperature=0, max_output_tokens=ecfg["max_output_tokens"],
        response_mime_type="application/json", response_schema=p["schema"],
        thinking_config=types.ThinkingConfig(**ecfg["thinking"])))
    return i18n.parse_reply(r)


def _verify(client, cfg: dict, images: list[bytes], sentence: str) -> bool:
    """문장이 두 사진 모두에 맞으면 True."""
    from google.genai import types
    vcfg = cfg["explainer"]["verify"]
    p = _prompt(cfg, vcfg["prompt"])
    contents = [types.Part.from_bytes(data=b, mime_type="image/jpeg") for b in images]
    contents.append(p["user"].format(sentence=sentence))
    r = client.models.generate_content(model=vcfg.get("model", cfg["explainer"]["model"]), contents=contents,
                                       config=types.GenerateContentConfig(
        system_instruction=p["system"], temperature=0, max_output_tokens=vcfg["max_output_tokens"],
        response_mime_type="application/json", response_schema=p["schema"],
        thinking_config=types.ThinkingConfig(**vcfg["thinking"])))
    out = json.loads(r.text)
    ok = bool(out.get("ok_a")) and bool(out.get("ok_b"))
    if not ok:
        log.info("explain_match 사실 확인 실패: %r (a=%r, b=%r)", sentence, out.get("seen_a"), out.get("seen_b"))
    return ok


def _timed(timeout_s: float, fn, *args):
    # with 블록은 끝날 때 스레드를 기다리므로 쓰지 않는다: 시간이 넘으면 기다리지 않고 바로 대체 문장으로
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(fn, *args).result(timeout=timeout_s)
    finally:
        pool.shutdown(wait=False)


def _valid(sentence: str, check: dict) -> bool:
    s = sentence.strip()
    return (s.startswith(check["starts_with"]) and s.rstrip(".!").endswith(check["ends_with"])
            and len(s) <= check["max_chars"] and not any(w in s for w in check["banned"]))


TRANSLATION_CHECKS = {"en": i18n.valid_sentence_en, "ja": i18n.valid_sentence_ja}


# ---------------------------------------------------------------- 작업

def explain_match(payload: dict, cfg: dict, engine=None, client=None, cache=None, counter=None) -> dict:
    missing = [k for k in REQUIRED if k not in payload]
    missing += [f"{s}_storage_key" for s in ("source", "candidate")
                if f"{s}_storage_key" not in payload and payload.get(f"{s}_image") is None]
    if missing:
        raise ValueError(f"필수 필드 누락: {missing}")
    ecfg = cfg["explainer"]
    m = cfg["models"]["explainer"]
    if cache is None or counter is None:
        c0, n0 = _cache_and_counter(cfg)
        cache, counter = cache or c0, counter or n0

    def result(text, source, reason=None, translations=None):
        # 번역은 VLM 문장에만 붙는다(템플릿은 한국어뿐, Backend도 TEMPLATE의 번역은 무시)
        return {"match_id": payload["match_id"], "source_photo_id": payload["source_photo_id"],
                "candidate_photo_id": payload["candidate_photo_id"], "explanation": text,
                "explanation_translations": translations if source == "VLM" else None, "source": source,
                "fallback_reason": reason, "llm_model": ecfg["model"] if source == "VLM" else None,
                "model_name": m["name"], "model_version": m["version"]}

    pair = "|".join(sorted([payload["source_photo_id"], payload["candidate_photo_id"]]))
    hit = cache.get(pair)
    if hit:
        return result(hit["explanation"], "VLM", translations=hit.get("translations"))

    template, hints = _template_and_hints(payload, engine, cfg)
    if not ecfg["enabled"]:
        return result(template, "TEMPLATE", "disabled")
    client = client or _client(cfg)
    if client is None:
        return result(template, "TEMPLATE", "no_api_key")
    if counter.incr(f"dalm:explain:count:{dt.date.today():%Y%m%d}") > ecfg["daily_limit"]:
        return result(template, "TEMPLATE", "daily_limit")

    try:
        images = [_jpeg(payload[f"{s}_image"] if payload.get(f"{s}_image") is not None else payload[f"{s}_storage_key"], cfg)
                  for s in ("source", "candidate")]
        started = time.perf_counter()
        out, usage = _timed(ecfg["timeout_s"], _ask, client, cfg, images, hints)
        ms = (time.perf_counter() - started) * 1000
        sentence = str(out.get("ko", out.get("sentence")) or "").strip()  # v4 이전 지시문은 sentence 키(되돌릴 때)
        if not _valid(sentence, _prompt(cfg)["check"]):
            log.info("explain_match 응답 검사 실패 match_id=%s: %r", payload["match_id"], sentence)
            return result(template, "TEMPLATE", "invalid")
        vcfg = ecfg.get("verify") or {}
        if vcfg.get("enabled") and not _timed(vcfg["timeout_s"], _verify, client, cfg, images, sentence):
            factors = payload.get("explanation_factors") or []
            generic = GENERIC_EXPLANATION.get(factors[0], DEFAULT_TEMPLATE) if factors else DEFAULT_TEMPLATE
            return result(generic, "TEMPLATE", "unverified")
    except FutureTimeout:
        log.warning("explain_match 시간 초과 match_id=%s", payload["match_id"])
        return result(template, "TEMPLATE", "timeout")
    except i18n.BadReply as e:  # 깨진 JSON·잘린 응답: 다시 불러도 같을 가능성이 커 재시도(error) 대신 검사 실패로
        log.warning("explain_match 응답 형식 오류 match_id=%s: %s", payload["match_id"], e)
        return result(template, "TEMPLATE", "invalid")
    except Exception as e:  # 네트워크·API·이미지 오류 모두 템플릿으로(매칭을 멈추지 않는다)
        log.warning("explain_match 오류 match_id=%s: %s", payload["match_id"], e)
        return result(template, "TEMPLATE", "error")

    log.info("explain_match match_id=%s tokens=%s ms=%d", payload["match_id"], usage, ms)
    translations = i18n.pick(out, _prompt(cfg), TRANSLATION_CHECKS, "explain_match", f"match_id={payload['match_id']}")
    cache.put(pair, {"explanation": sentence, "translations": translations})
    return result(sentence, "VLM", translations=translations)
