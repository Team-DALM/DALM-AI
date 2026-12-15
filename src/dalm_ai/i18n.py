"""영어·일본어 문구(사진 제목, 매칭 설명)의 형식 검사와 VLM JSON 응답 읽기.

한국어는 원문 필드(ai_title·explanation)에 두고 기존 검사(title.valid, explain._valid)를 그대로 쓴다.
영어·일본어는 한국어와 같은 VLM 호출에서 함께 받고, 언어마다 검사해 통과한 것만 *_translations에 넣는다.
검사 기준(길이·금지어·끝맺음)은 지시문 YAML의 check_en·check_ja에 둔다(임계값은 코드가 아닌 설정에).

- 길이를 넘은 값은 자르지 않고 뺀다(잘린 제목·문장을 보여 주느니 한국어를 보여 준다).
- 실패한 언어만 빼고 재시도하지 않는다.
"""

import json
import logging
import re

from dalm_ai.contracts import TRANSLATION_LANGS

log = logging.getLogger(__name__)

HANGUL = re.compile(r"[ᄀ-ᇿ㄰-㆏ꥠ-꥿가-힯ힰ-퟿]")
KANA_KANJI = re.compile(r"[぀-ヿㇰ-ㇿ㐀-䶿一-鿿豈-﫿]")
EMOJI = re.compile(r"[\U0001f000-\U0001faff☀-➿️]")
SENTENCE_END = re.compile(r"[.!?。！？](?=\s|$)")


class BadReply(ValueError):
    """VLM 응답이 JSON이 아니거나 잘렸다(최대 출력 토큰). 재시도해도 같을 가능성이 커 '형식 검사 실패'로 다룬다."""


def parse_reply(r) -> tuple[dict, dict]:
    """generate_content 응답 → (JSON dict, 토큰 수 {'in', 'out'})."""
    u = getattr(r, "usage_metadata", None)
    usage = {"in": getattr(u, "prompt_token_count", None), "out": getattr(u, "candidates_token_count", None)}
    finish = getattr((getattr(r, "candidates", None) or [None])[0], "finish_reason", None)
    if finish is not None and "MAX_TOKENS" in str(finish):
        raise BadReply(f"최대 출력 토큰에서 잘림 tokens={usage}")
    try:
        out = json.loads(r.text)
    except (TypeError, ValueError) as e:
        raise BadReply(f"JSON 아님: {str(r.text)[:200]!r}") from e
    if not isinstance(out, dict):
        raise BadReply(f"JSON 객체 아님: {str(r.text)[:200]!r}")
    return out, usage


def one_line(value) -> str:
    return " ".join(str(value or "").split())


def _common(s: str, check: dict) -> bool:
    low = s.lower()
    return (0 < len(s) <= check["max_chars"] and not HANGUL.search(s) and not EMOJI.search(s)
            and not any(w.lower() in low for w in check.get("banned", []))
            and not any(s.endswith(e) for e in check.get("banned_endings", [])))


# ---------------------------------------------------------------- 사진 제목

def valid_title_en(t: str, check: dict) -> bool:
    """Title Case 명사구: 주요 단어는 대문자로 시작, 마침표·따옴표로 끝나지 않음, 한글·가나·한자 없음, 동사 be·인칭 없음."""
    if not _common(t, check) or KANA_KANJI.search(t):
        return False
    words = t.split()
    minor = {w.lower() for w in check.get("minor_words", [])}
    banned_words = {w.lower() for w in check.get("banned_words", [])}
    for i, w in enumerate(words):
        core = w.strip("()[],:;-–—")
        if not core:
            continue
        if core.lower() in banned_words:
            return False
        first = core[0]
        if first.isalpha() and not first.isupper() and (i in (0, len(words) - 1) or core.lower() not in minor):
            return False
    return True


def valid_title_ja(t: str, check: dict) -> bool:
    """명사로 끝나는 짧은 구: 「」·마침표 없음(banned·banned_endings), 한글 없음, 가나나 한자가 있음."""
    return _common(t, check) and bool(KANA_KANJI.search(t))


# ---------------------------------------------------------------- 매칭 설명

def valid_sentence_en(s: str, check: dict) -> bool:
    """한 문장: 대문자로 시작해 마침표(또는 !)로 끝나고, 중간에 문장 끝이 없음. 뻔한 표현·한글·가나·한자 없음."""
    if not _common(s, check) or KANA_KANJI.search(s):
        return False
    return s[0].isupper() and s[-1] in ".!" and len(SENTENCE_END.findall(s)) == 1


def valid_sentence_ja(s: str, check: dict) -> bool:
    """です・ます체 한 문장: 끝(。 앞)이 ends_with 중 하나, 중간에 문장 끝(。！？) 없음, 한글 없음, 가나·한자 있음."""
    if not _common(s, check) or not KANA_KANJI.search(s):
        return False
    body = s.rstrip("。.！!")
    return (any(body.endswith(e) for e in check["ends_with"])
            and not re.search(r"[。！？!?]", body))


# ---------------------------------------------------------------- 고르기

def pick(out: dict, prompt: dict, validators: dict, what: str, ref: str) -> dict | None:
    """VLM 응답에서 검사를 통과한 언어만 {"en": …, "ja": …}. 하나도 없으면 None.
    지시문에 check_<언어>가 없으면(옛 지시문) 그 언어는 받지 않은 것으로 본다."""
    picked = {}
    for lang in TRANSLATION_LANGS:
        check = prompt.get(f"check_{lang}")
        if not check:
            continue
        text = one_line(out.get(lang))
        if validators[lang](text, check):
            picked[lang] = text
        else:
            log.info("%s %s 검사 실패(그 언어만 뺌) %s: %r", what, lang, ref, text)
    return picked or None


# ---------------------------------------------------------------- 엽서 번역(사용자가 쓴 글)

def _postcard_common(s: str, check: dict) -> bool:
    """비어 있지 않고 max_chars 이하. 금지어·끝맺음 검사는 하지 않는다(사용자가 쓴 글의 말투를 그대로 옮긴다)."""
    return 0 < len(s) <= check["max_chars"]


def valid_postcard_ko(s: str, check: dict) -> bool:
    return _postcard_common(s, check) and bool(HANGUL.search(s))


def valid_postcard_en(s: str, check: dict) -> bool:
    return _postcard_common(s, check) and not HANGUL.search(s) and not KANA_KANJI.search(s)


def valid_postcard_ja(s: str, check: dict) -> bool:
    return _postcard_common(s, check) and not HANGUL.search(s) and bool(KANA_KANJI.search(s))
