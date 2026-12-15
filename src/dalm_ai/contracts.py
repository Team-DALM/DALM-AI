"""Backend와 합의한 인터페이스 상수 (docs/specs/03_API_및_파트간_인터페이스.pdf)."""

ELEMENTS = ("scene", "object_action", "composition", "color", "mood")

CHECKS = (
    "QUALITY",
    "SCREENSHOT",
    "TEXT_DOMINANT",
    "QR_BARCODE",
    "SENSITIVE_INFORMATION",
    "SAFETY",
    "ADVERTISEMENT",
)

# 대표 사유 우선순위(앞이 높음). DUPLICATE_PHOTO는 Backend 판정이라 없다.
REJECTION_PRIORITY = (
    "SEXUAL_OR_VIOLENT",
    "SENSITIVE_INFORMATION",
    "QR_OR_BARCODE",
    "SCREENSHOT",
    "TEXT_DOMINANT",
    "ADVERTISEMENT",
    "TOO_DARK",
    "TOO_BLURRY",
)

# 거절 코드를 만들어 내는 검사 항목.
REJECTION_CHECK = {
    "SEXUAL_OR_VIOLENT": "SAFETY",
    "SENSITIVE_INFORMATION": "SENSITIVE_INFORMATION",
    "QR_OR_BARCODE": "QR_BARCODE",
    "SCREENSHOT": "SCREENSHOT",
    "TEXT_DOMINANT": "TEXT_DOMINANT",
    "ADVERTISEMENT": "ADVERTISEMENT",
    "TOO_DARK": "QUALITY",
    "TOO_BLURRY": "QUALITY",
}


def representative_rejection(codes) -> str | None:
    """걸린 거절 코드 중 우선순위가 가장 높은 1개를 고른다."""
    codes = set(codes)
    for code in REJECTION_PRIORITY:
        if code in codes:
            return code
    return None


# 다국어 문구. 한국어 원문은 ai_title·explanation에 두고, 영어·일본어는 *_translations에 {"en": …, "ja": …}로 보낸다.
# 검사를 통과한 언어만 넣고, 하나도 없으면 null(Backend는 그 언어 화면에 한국어를 보여 준다).
TRANSLATION_LANGS = ("en", "ja")
# Backend가 번역을 저장하는 길이 상한(넘으면 오류 없이 버림). 워커의 언어별 검사는 이보다 짧게 잡는다.
TRANSLATION_MAX_CHARS = {"ai_title": 100, "explanation": 200}
