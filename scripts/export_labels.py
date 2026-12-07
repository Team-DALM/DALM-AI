"""라벨 코드 → 한국어 표시 이름 매핑표를 만든다(프론트·백엔드 공유용). 어휘를 바꾸면 다시 실행한다.

    uv run python scripts/export_labels.py            # docs/labels-ko.json

extract_features 응답의 labels는 영어 코드(예: "sky_view", "calm")이고, 화면에는 이 표의 한국어를 쓴다.
- ko: 기본 표시 이름. 분위기는 "차분한"처럼 꾸미는 말 형태
- noun: 분위기의 이름 형태("차분함"). 그래프·목록 이름에 쓴다
- tag: 시간대·날씨의 해시태그 형태("저녁빛", "비"). 없으면 ko
"""

import argparse
import json

from dalm_ai.config import REPO_ROOT, load_config
from dalm_ai.model.text import Vocab


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "v0.yaml"))
    ap.add_argument("--out", default=str(REPO_ROOT / "docs" / "labels-ko.json"))
    args = ap.parse_args()
    cfg = load_config(args.config)
    v = Vocab(cfg["encoder"]["vocab"])

    def pick(group: dict, keys: tuple[str, ...]) -> dict:
        # label: false 항목은 라벨로 나가지 않으므로 뺀다
        return {code: {k: e[k] for k in keys if k in e} for code, e in group.items() if e.get("label", True)}

    out = {
        "encoder_version": cfg["models"]["encoder"]["version"],
        "labels.scene": {
            "place": pick(v.places, ("ko",)),
            "time": pick(v.times, ("ko", "tag")),
            "weather": pick(v.weathers, ("ko", "tag")),
        },
        "labels.objects": pick(v.objects, ("ko",)),
        "labels.mood": pick(v.moods, ("ko", "noun")),
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)
        f.write("\n")
    n = sum(len(g) for g in out["labels.scene"].values()) + len(out["labels.objects"]) + len(out["labels.mood"])
    print(f"저장: {args.out} ({n}개 코드)")


if __name__ == "__main__":
    main()
