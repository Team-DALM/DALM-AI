"""적합성 검사 평가·학습용 공개 라벨 데이터에서 사진을 조금씩 받아 온다(Hugging Face datasets-server rows API).
폴더 이름이 기대 판정이다(거절 코드 또는 PASSED).

    uv run python scripts/fetch_validator_eval.py --out data/external/validator

받은 사진은 커밋하지 않는다(data/는 .gitignore). 같은 seed면 같은 행을 받는다. 결과는 inspect_model.py로 본다:

    uv run python scripts/inspect_model.py . --root data/external/validator --out runs/validator-eval

성적·폭력 이미지는 수집하지 않는다(CLAUDE.md). 실제 신분증·카드도 쓰지 않는다.
"""

import argparse
import csv
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np

API = "https://datasets-server.huggingface.co/rows"

# (기대 거절 코드 폴더, 데이터셋, config, split, 장수, 라이선스·출처 메모)
SOURCES = [
    ("SCREENSHOT", "bevaya/RICO-Screen2Words", "default", "test", 60, "Rico 안드로이드 앱 화면, CC BY 4.0"),
    ("SCREENSHOT", "HuggingFaceM4/WebSight", "v0.2", "train", 40, "합성 웹페이지 화면, CC BY 4.0"),
    ("TEXT_DOMINANT", "nielsr/funsd", "default", "test", 50, "스캔한 양식 문서(FUNSD), 연구용"),
    ("TEXT_DOMINANT", "naver-clova-ix/cord-v2", "default", "test", 60, "영수증 사진(CORD), CC BY 4.0"),
    ("ADVERTISEMENT", "dchen278/pitt-ads-full", "default", "train", 100, "Pitt Image Ads, 연구용"),
    # 거절하면 안 되는 일상 사진(오차단 확인, 검사 헤드 학습의 음성 예시). 이미지는 COCO 공식 서버에서 받는다.
    ("PASSED", "phiyodr/coco2017", "default", "validation", 400, "COCO 2017 val 일상 사진(Flickr), 주석 CC BY 4.0"),
]


def get_json(url: str, retries: int = 6):
    for i in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r:
                return json.load(r)
        except Exception:  # 429(요청 과다) 포함: 점점 길게 기다렸다가 다시
            if i == retries - 1:
                raise
            time.sleep(10 * 2 ** i)


def rows(dataset, config, split, offset, length):
    q = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                "offset": offset, "length": length})
    return get_json(f"{API}?{q}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/external/validator")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", help="이 폴더(거절 코드 또는 PASSED)만 받는다. manifest는 기존 것에 합친다")
    args = ap.parse_args()
    out = Path(args.out)
    rng = np.random.default_rng(args.seed)
    manifest, seen = [], set()
    for code, dataset, config, split, n, note in SOURCES:
        if args.only and code != args.only:
            continue
        total = rows(dataset, config, split, 0, 1)["num_rows_total"]
        # 연속 구간은 비슷한 사진이 몰릴 수 있어 여러 위치에서 조금씩 받는다
        chunk = min(10, n)
        starts = sorted(rng.choice(max(1, total - chunk), size=-(-n // chunk), replace=False))
        folder = out / code
        folder.mkdir(parents=True, exist_ok=True)
        got = 0
        for s in starts:
            for r in rows(dataset, config, split, int(s), chunk)["rows"]:
                if got >= n:
                    break
                row = r["row"]
                src = row["image"]["src"] if "image" in row else row["coco_url"]
                name = f"{dataset.split('/')[1]}_{r['row_idx']:07d}.jpg"
                path = folder / name
                if path in seen:  # 구간이 겹치면 같은 행이 두 번 나온다
                    continue
                seen.add(path)
                if not path.exists():
                    with urllib.request.urlopen(src, timeout=60) as resp:
                        path.write_bytes(resp.read())
                manifest.append({"expected": code, "dataset": dataset, "config": config, "split": split,
                                 "row_idx": r["row_idx"], "path": str(path.relative_to(out)), "note": note})
                got += 1
        print(f"{code:14s} {dataset:32s} {got}장")
    mpath = out / "manifest.csv"
    if args.only and mpath.exists():
        with mpath.open(encoding="utf-8") as f:
            manifest = [r for r in csv.DictReader(f) if r["expected"] != args.only] + manifest
    with mpath.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(manifest[0]))
        w.writeheader()
        w.writerows(manifest)
    print(f"저장: {out}/manifest.csv ({len(manifest)}장)")


if __name__ == "__main__":
    main()
