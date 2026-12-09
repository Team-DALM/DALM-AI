"""AI 순간 제목(extract_features의 ai_title): 사진 한 장을 VLM(Gemini)에 보내 짧은 제목을 받는다.

라벨 템플릿 제목(model.text.make_title)은 어휘에 없는 사물(당구대 등)이나 라벨이 틀린 사진에서 엉뚱한 제목이 나와
(팀 사진 30장 중 14장) VLM 제목을 먼저 쓴다. 어떤 이유로든 VLM 제목을 못 받으면 예외를 올리지 않고 템플릿 제목을 쓴다.
특징 추출은 이 작업 때문에 실패하지 않는다.

- 꺼짐(titler.enabled false), 키 없음(GEMINI_API_KEY), 하루 상한 초과 → 호출하지 않음
- 시간 초과, 오류, 응답 검사 실패 → 템플릿
- VLM 제목은 photo_id마다 저장해 다시 부르지 않는다(같은 사진 재요청은 같은 결과)
"""

import datetime as dt
import io
import json
import logging
import os
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path

import yaml
from PIL import Image

from dalm_ai.config import REPO_ROOT
from dalm_ai.explain import MemoryCounter, RedisCounter, _client
from dalm_ai.model.store import MemoryFeatureStore, RedisFeatureStore, store_backend

log = logging.getLogger(__name__)

_state: dict = {}


def _cache_and_counter(cfg: dict):
    """특징 저장소와 같은 Redis(또는 메모리). 키 공간은 titler 이름·major.minor 버전으로 나눈다(지시문이 바뀌면 제목도 새로)."""
    if "cache" not in _state:
        m = cfg["models"]["titler"]
        if store_backend(cfg) == "redis":
            import redis
            client = redis.Redis.from_url(os.environ.get("DALM_FEATURE_STORE_URL", "redis://localhost:6379/2"))
            ns = f"dalm:title:{m['name']}:v{'.'.join(m['version'].split('.')[:2])}"
            _state["cache"] = RedisFeatureStore("unused", ns, cfg["titler"]["cache_ttl_s"], client=client)
            _state["counter"] = RedisCounter(client)
        else:
            _state["cache"], _state["counter"] = MemoryFeatureStore(), MemoryCounter()
    return _state["cache"], _state["counter"]


def _prompt(cfg: dict) -> dict:
    path = Path(cfg["titler"]["prompt"])
    path = path if path.is_absolute() else REPO_ROOT / path
    key = f"prompt:{path}"
    if key not in _state:
        with path.open(encoding="utf-8") as f:
            _state[key] = yaml.safe_load(f)
    return _state[key]


def valid(title: str, check: dict) -> bool:
    t = title.strip()
    return (0 < len(t) <= check["max_chars"] and not any(t.endswith(e) for e in check["banned_endings"])
            and not any(w in t for w in check["banned"]))


def _jpeg(img: Image.Image, side: int) -> bytes:
    im = img.convert("RGB")
    im.thumbnail((side, side), Image.BICUBIC)
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return buf.getvalue()


def _ask(client, cfg: dict, image: bytes, hints: dict) -> dict:
    from google.genai import types
    tcfg, p = cfg["titler"], _prompt(cfg)
    r = client.models.generate_content(
        model=tcfg["model"],
        contents=[types.Part.from_bytes(data=image, mime_type="image/jpeg"), p["user"].format(**hints)],
        config=types.GenerateContentConfig(
            system_instruction=p["system"], temperature=0, max_output_tokens=tcfg["max_output_tokens"],
            response_mime_type="application/json", response_schema=p["schema"],
            thinking_config=types.ThinkingConfig(**tcfg["thinking"])))
    return json.loads(r.text)


def vlm_title(photo_id: str, img: Image.Image, labels: dict, vocab, cfg: dict,
              client=None, cache=None, counter=None) -> tuple[str | None, str | None]:
    """(VLM 제목, None) 또는 (None, 대체 이유). 예외를 올리지 않는다."""
    tcfg = cfg.get("titler") or {}
    if not tcfg.get("enabled"):
        return None, "disabled"
    if cache is None or counter is None:
        c0, n0 = _cache_and_counter(cfg)
        cache, counter = cache or c0, counter or n0
    hit = cache.get(photo_id)
    if hit:
        return hit["title"], None
    client = client or _client(cfg)
    if client is None:
        return None, "no_api_key"
    if counter.incr(f"dalm:title:count:{dt.date.today():%Y%m%d}") > tcfg["daily_limit"]:
        return None, "daily_limit"

    hints = {k: ", ".join(vocab.ko(c) for c in labels.get(k) or []) or "없음" for k in ("scene", "objects", "mood")}
    try:
        image = _jpeg(img, tcfg["image_side"])
        # with 블록은 끝날 때 스레드를 기다리므로 쓰지 않는다: 시간이 넘으면 기다리지 않고 바로 템플릿으로
        pool = ThreadPoolExecutor(max_workers=1)
        try:
            out = pool.submit(_ask, client, cfg, image, hints).result(timeout=tcfg["timeout_s"])
        finally:
            pool.shutdown(wait=False)
    except FutureTimeout:
        log.warning("ai_title 시간 초과 photo_id=%s", photo_id)
        return None, "timeout"
    except Exception as e:  # 네트워크·API·이미지 오류 모두 템플릿으로(특징 추출을 멈추지 않는다)
        log.warning("ai_title 오류 photo_id=%s: %s", photo_id, e)
        return None, "error"

    title = " ".join(str(out.get("title", "")).split())
    if not valid(title, _prompt(cfg)["check"]):
        log.info("ai_title 응답 검사 실패 photo_id=%s: %r", photo_id, title)
        return None, "invalid"
    cache.put(photo_id, {"title": title})
    return title, None
