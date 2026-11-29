"""라벨 어휘, AI 순간 제목, 매칭 설명 문장(한국어)."""

import hashlib
import re
from pathlib import Path

import yaml

from dalm_ai.config import REPO_ROOT

GENERIC_EXPLANATION = {
    "scene": "두 사진이 담은 장면이 닮았어요.",
    "object_action": "두 사진 속 사물의 모습이 닮았어요.",
    "composition": "두 사진의 구도가 닮았어요.",
    "color": "두 사진의 색감이 닮았어요.",
    "mood": "두 사진의 분위기가 닮았어요.",
}


def has_batchim(word: str) -> bool:
    ch = word[-1]
    return "가" <= ch <= "힣" and (ord(ch) - ord("가")) % 28 != 0


def josa(word: str, with_batchim: str, without: str) -> str:
    return word + (with_batchim if has_batchim(word) else without)


class Vocab:
    def __init__(self, path: str | Path):
        path = Path(path)
        if not path.is_absolute():
            path = REPO_ROOT / path
        with path.open(encoding="utf-8") as f:
            raw = yaml.safe_load(f)
        self.places: dict = raw["scene"]["place"]
        self.times: dict = raw["scene"]["time"]
        self.weathers: dict = raw["scene"]["weather"]
        self.objects: dict = raw["objects"]
        self.moods: dict = raw["moods"]
        self.titles: list[str] = raw["titles"]
        self.object_groups: dict = raw.get("object_groups", {})
        for g, e in self.object_groups.items():
            unknown = set(e["members"]) - set(self.objects)
            if unknown:
                raise ValueError(f"object_groups.{g}에 없는 사물 코드: {sorted(unknown)}")

        self.kind: dict[str, str] = {}
        for kind, group in [("place", self.places), ("time", self.times), ("weather", self.weathers),
                            ("object", self.objects), ("mood", self.moods)]:
            for code in group:
                if code in self.kind:
                    raise ValueError(f"어휘 코드 중복: {code}")
                self.kind[code] = kind
        self.entry = {**self.places, **self.times, **self.weathers, **self.objects, **self.moods}
        # YAML 흐름 표기에서 프롬프트에 쉼표를 따옴표 없이 쓰면 값이 잘려 None 키가 생긴다
        broken = [c for c, e in self.entry.items() if any(v is None for v in e.values()) or "prompt" not in e]
        if broken:
            raise ValueError(f"어휘 항목 형식 오류(쉼표가 든 프롬프트는 따옴표로): {broken}")

    # 프롬프트 묶음(백본 텍스트 캐시 키로 쓰므로 tuple)
    def place_prompts(self):
        return tuple(f"a photo of {e['prompt']}." for e in self.places.values())

    def time_prompts(self):
        return tuple(f"a photo taken {e['prompt']}." for e in self.times.values())

    def weather_prompts(self):
        return tuple(f"a photo taken {e['prompt']}." for e in self.weathers.values())

    def object_prompts(self):
        return tuple(f"a photo of {e['prompt']}." for e in self.objects.values())

    def mood_prompts(self):
        return tuple(e["prompt"] for e in self.moods.values())

    def ko(self, code: str) -> str:
        return (self.entry.get(code) or self.object_groups[code])["ko"]


def _pick(seed: str, n: int) -> int:
    return int.from_bytes(hashlib.sha256(seed.encode()).digest()[:4], "big") % n


def make_title(photo_id: str, labels: dict, vocab: Vocab) -> str:
    slots = {}
    for code in labels["scene"]:
        kind = vocab.kind[code]
        slots[kind] = vocab.entry[code]["adj"] if kind == "weather" else vocab.ko(code)
    if labels["objects"]:
        slots["object"] = vocab.ko(labels["objects"][0])
    if labels["mood"]:
        slots["mood"] = vocab.ko(labels["mood"][0])

    usable = [t for t in vocab.titles if set(re.findall(r"{(\w+)}", t)) <= set(slots)]
    # 슬롯이 많은(구체적인) 템플릿 우선: 2개 이상 → 1개 → 0개
    for need in (2, 1, 0):
        rich = [t for t in usable if len(re.findall(r"{(\w+)}", t)) >= need]
        if rich:
            usable = rich
            break
    title = usable[_pick(photo_id, len(usable))].format(**slots)
    return title[:100]


def _scene_phrase(codes: list[str], vocab: Vocab) -> str:
    by_kind = {vocab.kind[c]: c for c in codes}
    words = []
    if "weather" in by_kind:
        w = vocab.entry[by_kind["weather"]]
        words.append(w["adj"] if ("time" in by_kind or "place" in by_kind) else w["ko"])
    for kind in ("time", "place"):
        if kind in by_kind:
            words.append(vocab.ko(by_kind[kind]))
    return " ".join(words)


# 두 요소를 한 문장으로 이을 때 문장 안 순서(장면 → 사물 → 분위기 → 구도 → 색감)
_ORDER = ["scene", "object_action", "mood", "composition", "color"]


def make_explanation(factors: list[str], common: dict, vocab: Vocab) -> str:
    """닮은 요소(factors, 점수 순) 중 앞의 두 개를 한 문장으로. 장면·사물·분위기는 두 사진의
    공통 라벨(common: scene·objects·mood)이 있을 때만 말하고, 구도·색감은 라벨 없이 말한다.
    공통 라벨이 하나도 없으면 첫 요소의 라벨 없는 문장."""
    parts: dict[str, str | None] = {}
    for f in factors:
        if f == "scene" and common.get("scene"):
            parts[f] = _scene_phrase(common["scene"], vocab)
        elif f == "object_action" and common.get("objects"):
            parts[f] = vocab.ko(common["objects"][0])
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
        return f"두 사진 모두 {vocab.ko(w)} 분위기예요."

    head = {"scene": lambda x: f"두 사진 모두 {josa(x, '을', '를')} 담고 있고,",
            "object_action": lambda x: f"두 사진 모두 {josa(x, '이', '가')} 보이고,",
            "mood": lambda x: f"두 사진 모두 분위기가 {vocab.entry[x]['conj']},"}[first](w)
    second, x = rest[0], parts[rest[0]]
    tail = {"object_action": lambda: f"{x}도 보여요.",
            "mood": lambda: f"분위기도 {vocab.entry[x]['pred']}.",
            "composition": lambda: "구도도 닮았어요.",
            "color": lambda: "색감도 닮았어요."}[second]()
    return f"{head} {tail}"
