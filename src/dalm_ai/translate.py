"""엽서 번역(/internal/v1/postcard-translations): 사용자가 쓴 엽서의 원문 언어를 판정하고 나머지 언어로 옮긴다.

한 번의 Gemini 호출(텍스트만)에서 {source_language, ko, en, ja}를 받는다. 원문 언어 칸은 원문 그대로라 결과에서 뺀다.
받는 사람의 언어가 원문과 다를 때만 Backend가 작업을 만든다. 엽서 하나에 작업은 하나라 캐시는 두지 않는다.

- 언어별 검사(i18n.valid_postcard_*): 실패한 언어만 빼고 보낸다(자르기·재시도 없음). 원문과 똑같으면 번역이 안 된 것이라 뺀다.
  제목·설명과 달리 금지어·끝맺음 검사는 하지 않는다(사용자가 쓴 글).
- 실패(TranslateFailure): 시간 초과·API·네트워크 오류는 재시도, 깨진 JSON·원문 언어 판정 불가·하루 상한은 재시도하지 않음.
- 엽서 내용은 로그·실패 메시지에 넣지 않는다. postcard_id, 언어, 길이, 이유만 남긴다.
"""

import datetime as dt
import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from pathlib import Path

import yaml

from dalm_ai import i18n
from dalm_ai.config import REPO_ROOT
from dalm_ai.explain import MemoryCounter, RedisCounter, _client
from dalm_ai.model.store import store_backend

log = logging.getLogger(__name__)

LANGS = ("ko", "en", "ja")
REQUIRED = ("postcard_id", "content")
CHECKS = {"ko": i18n.valid_postcard_ko, "en": i18n.valid_postcard_en, "ja": i18n.valid_postcard_ja}

_state: dict = {}


class TranslateFailure(Exception):
    """result 대신 failure로 보낼 실패. message에는 엽서 내용을 넣지 않는다."""

    def __init__(self, code: str, message: str, retryable: bool):
        super().__init__(message)
        self.code, self.retryable = code, retryable


def available(cfg: dict) -> str | None:
    """번역을 할 수 없는 이유(꺼짐·키 없음) 또는 None. 할 수 없으면 워커는 작업을 가져가지 않는다(작업은 대기로 남음)."""
    if not (cfg.get("translator") or {}).get("enabled"):
        return "disabled"
    if not os.environ.get("GEMINI_API_KEY", "").strip():
        return "no_api_key"
    return None


def _counter(cfg: dict):
    if "counter" not in _state:
        if store_backend(cfg) == "redis":
            import redis
            _state["counter"] = RedisCounter(redis.Redis.from_url(
                os.environ.get("DALM_FEATURE_STORE_URL", "redis://localhost:6379/2")))
        else:
            _state["counter"] = MemoryCounter()
    return _state["counter"]


def _prompt(cfg: dict) -> dict:
    path = Path(cfg["translator"]["prompt"])
    path = path if path.is_absolute() else REPO_ROOT / path
    key = f"prompt:{path}"
    if key not in _state:
        with path.open(encoding="utf-8") as f:
            _state[key] = yaml.safe_load(f)
    return _state[key]


def _ask(client, cfg: dict, content: str, sender_locale: str | None) -> tuple[dict, dict]:
    from google.genai import types
    tcfg, p = cfg["translator"], _prompt(cfg)
    r = client.models.generate_content(
        model=tcfg["model"],
        contents=[p["user"].format(sender_locale=sender_locale or "unknown", content=content)],
        config=types.GenerateContentConfig(
            system_instruction=p["system"], temperature=0, max_output_tokens=tcfg["max_output_tokens"],
            response_mime_type="application/json", response_schema=p["schema"],
            thinking_config=types.ThinkingConfig(**tcfg["thinking"])))
    return i18n.parse_reply(r)


def clean(out: dict, content: str, source: str, postcard_id: str, check: dict | None = None) -> dict | None:
    """원문 언어 키를 빼고, 검사에 걸린 언어와 원문과 똑같은 번역을 뺀다. 남은 게 없으면 None."""
    picked = {}
    original, check = content.strip(), check if check is not None else {"max_chars": 400}
    for lang in LANGS:
        if lang == source:
            continue
        value = out.get(lang)
        text = value.strip() if isinstance(value, str) else ""
        reason = ("empty" if not text else "same_as_original" if text == original
                  else None if CHECKS[lang](text, check) else "check")
        if reason:
            log.info("translate_postcard %s 뺌 postcard_id=%s len=%d reason=%s", lang, postcard_id, len(text), reason)
            continue
        picked[lang] = text
    return picked or None


def translate_postcard(payload: dict, cfg: dict, client=None, counter=None) -> dict:
    """{postcard_id, source_language, translations, llm_model, model_name, model_version}. 실패는 TranslateFailure."""
    missing = [k for k in REQUIRED if k not in payload]
    if missing:
        raise ValueError(f"필수 필드 누락: {missing}")
    tcfg, m = cfg["translator"], cfg["models"]["translator"]
    postcard_id, content = str(payload["postcard_id"]), str(payload["content"])
    reason = available(cfg) if client is None else (None if tcfg.get("enabled") else "disabled")
    if reason:
        raise TranslateFailure("TRANSLATOR_UNAVAILABLE", f"translator {reason}", retryable=True)
    client = client or _client(cfg)
    counter = counter or _counter(cfg)
    if counter.incr(f"dalm:translate:count:{dt.date.today():%Y%m%d}") > tcfg["daily_limit"]:
        raise TranslateFailure("DAILY_LIMIT_EXCEEDED", "translator daily limit", retryable=False)

    started = time.perf_counter()
    # with 블록은 끝날 때 스레드를 기다리므로 쓰지 않는다: 시간이 넘으면 기다리지 않고 바로 실패로
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        out, usage = pool.submit(_ask, client, cfg, content, payload.get("sender_locale")).result(
            timeout=tcfg["timeout_s"])
    except FutureTimeout:
        log.warning("translate_postcard 시간 초과 postcard_id=%s", postcard_id)
        raise TranslateFailure("TRANSLATION_TIMEOUT", f"timeout {tcfg['timeout_s']}s", retryable=True) from None
    except i18n.BadReply as e:  # 메시지에 응답(번역문)이 들어 있어 남기지 않는다
        cut = "max_tokens" if "MAX_TOKENS" in str(e) else "json"
        log.warning("translate_postcard 응답 형식 오류 postcard_id=%s len=%d reason=%s", postcard_id, len(content), cut)
        raise TranslateFailure("INVALID_RESPONSE", f"bad reply ({cut})", retryable=False) from None
    except Exception as e:  # 네트워크·API 오류(429·5xx 등)
        log.warning("translate_postcard 오류 postcard_id=%s: %s", postcard_id, type(e).__name__)
        raise TranslateFailure("LLM_UNAVAILABLE", type(e).__name__, retryable=True) from None
    finally:
        pool.shutdown(wait=False)
    ms = (time.perf_counter() - started) * 1000
    log.info("translate_postcard postcard_id=%s tokens=%s ms=%d", postcard_id, usage, ms)

    source = out.get("source_language")
    if source not in LANGS:
        log.info("translate_postcard 원문 언어 판정 불가 postcard_id=%s len=%d source=%r",
                 postcard_id, len(content), source if source in ("unknown", None) else "other")
        raise TranslateFailure("SOURCE_LANGUAGE_UNKNOWN", "source language not ko/en/ja", retryable=False)
    translations = clean(out, content, source, postcard_id, _prompt(cfg)["check"])
    log.info("translate_postcard postcard_id=%s source=%s languages=%s", postcard_id, source,
             sorted(translations or {}))
    return {"postcard_id": postcard_id, "source_language": source, "translations": translations,
            "llm_model": tcfg["model"], "model_name": m["name"], "model_version": m["version"]}
