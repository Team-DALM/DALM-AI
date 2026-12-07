"""라벨 어휘, AI 순간 제목, 매칭 설명 문장(한국어)."""

import hashlib
import re
from pathlib import Path

import yaml

from dalm_ai.config import REPO_ROOT

from dalm_scoring import GENERIC_EXPLANATION, has_batchim, josa  # noqa: F401  (한국어 규칙은 패키지 하나에)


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
        self.summary: dict = raw.get("summary", {})  # 한 달 요약 문장 템플릿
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


def make_explanation(factors: list[str], common: dict, vocab: Vocab) -> str:
    """닮은 이유 템플릿 문장. 구현은 Backend와 같은 dalm_scoring 패키지에 있다."""
    from dalm_scoring import make_explanation as _make

    from dalm_ai.scoring_config import vocab_export
    return _make(factors, common, vocab_export(vocab))
