"""폴더(하위 폴더 포함)의 사진으로 모델 v0를 돌려 검사 원시 점수·라벨·제목·지연·요소별 코사인 분포를 본다.
임계값·cosine_range 보정용.

    uv run python scripts/inspect_model.py samples                              # data/storage/samples
    uv run python scripts/inspect_model.py . --root data/dataset --out runs/dataset
"""

import argparse
import csv
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from dalm_ai.config import REPO_ROOT, load_config
from dalm_ai.contracts import CHECKS, ELEMENTS, representative_rejection
from dalm_ai.model.service import Engine
from dalm_ai.model.store import MemoryFeatureStore
from dalm_ai.model.text import make_title

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="root 기준 폴더")
    ap.add_argument("--root", help="storage root (기본: 설정의 storage.root)")
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "v0.yaml"))
    ap.add_argument("--device")
    ap.add_argument("--out", help="결과 저장 폴더(scores.csv, features.npz)")
    ap.add_argument("--rerank-sample", type=int, default=5, help="재정렬 결과를 보여줄 기준 사진 수")
    args = ap.parse_args()

    try:
        from pillow_heif import register_heif_opener
        register_heif_opener()
    except ImportError:
        pass

    cfg = load_config(args.config)
    if args.device:
        cfg["runtime"]["device"] = args.device
    if args.root:
        cfg["storage"]["root"] = str((REPO_ROOT / args.root).resolve())
    t = time.perf_counter()
    eng = Engine(cfg, store=MemoryFeatureStore())
    print(f"백본 로딩 {time.perf_counter() - t:.1f}s (device={cfg['runtime']['device']})")

    root = (REPO_ROOT / cfg["storage"]["root"]).resolve()
    keys = sorted(str(p.relative_to(root)) for p in (root / args.folder).rglob("*")
                  if p.is_file() and p.suffix.lower() in EXTS)
    print(f"사진 {len(keys)}장")

    rows, ms = [], {"photo": [], "check": [], "encode": []}
    for i, key in enumerate(keys):
        t0 = time.perf_counter()
        photo = eng.photo(key, key)
        t1 = time.perf_counter()
        codes, _, raw = eng.check(photo, list(CHECKS))
        t2 = time.perf_counter()
        vectors, labels, info = eng.encode(photo)
        t3 = time.perf_counter()
        ms["photo"].append((t1 - t0) * 1000)
        ms["check"].append((t2 - t1) * 1000)
        ms["encode"].append((t3 - t2) * 1000)
        eng.store.put(key, {"vectors": {e: [float(x) for x in vectors[e]] for e in ELEMENTS}, "labels": labels,
                            "people": info["people"]})

        code = representative_rejection(codes)
        rows.append({"key": key, "group": str(Path(key).parent), "verdict": code or "PASSED",
                     "all_codes": "|".join(codes), **raw,
                     "title": make_title(key, labels, eng.vocab), "people": info["people"],
                     "labels": json.dumps(labels, ensure_ascii=False)})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(keys)}")

    # ---------------------------------------------------------------- 검사
    print("\n[검사 결과]", dict(Counter(r["verdict"] for r in rows)))
    for r in rows:
        if r["verdict"] != "PASSED":
            print(f"  {r['verdict']:22s} {r['key']}  (전체: {r['all_codes']})")
    print("\n[검사 원시 점수 분위수] p50 / p90 / p99 / max")
    for k in ["sharpness", "mean_l", "bright_frac", "screenshot", "text_dominant", "advertisement",
              "sensitive_information", "content_sum", "violence", "nsfw"]:
        v = np.array([r[k] for r in rows if k in r], dtype=float)
        if len(v):
            q = np.percentile(v, [50, 90, 99])
            print(f"  {k:22s} {q[0]:.4g} / {q[1]:.4g} / {q[2]:.4g} / {v.max():.4g}")
    print("\n[지연 ms p50/p95] " + ", ".join(
        f"{k} {np.median(v):.0f}/{np.percentile(v, 95):.0f}" for k, v in ms.items()))

    # ---------------------------------------------------------------- 요소별 코사인
    groups = np.array([r["group"] for r in rows])
    mats = {e: np.array([eng.store.get(k)["vectors"][e] for k in keys], dtype=np.float32) for e in ELEMENTS}
    iu = np.triu_indices(len(keys), 1)
    same = groups[iu[0]] == groups[iu[1]]
    print(f"\n[요소별 코사인] 전체 쌍 {len(iu[0])}개 (같은 폴더 {same.sum()}개)")
    print(f"  {'':14s} {'전체 p5':>8s} {'p50':>6s} {'p95':>6s} {'p99':>6s} | {'같은폴더 p50':>10s} {'다른폴더 p50':>10s}")
    for e in ELEMENTS:
        cos = (mats[e] @ mats[e].T)[iu]
        q = np.percentile(cos, [5, 50, 95, 99])
        print(f"  {e:14s} {q[0]:8.3f} {q[1]:6.3f} {q[2]:6.3f} {q[3]:6.3f} | "
              f"{np.median(cos[same]):10.3f} {np.median(cos[~same]):10.3f}")

    # ---------------------------------------------------------------- 재정렬 샘플
    rng = np.random.default_rng(0)
    print("\n[재정렬 샘플]")
    for src in rng.choice(keys, size=min(args.rerank_sample, len(keys)), replace=False):
        t = time.perf_counter()
        res = eng.rerank_candidates({"source_photo_id": src, "candidate_photo_ids": [k for k in keys if k != src]})
        print(f"  {src} → {len(res['candidates'])}개 통과 ({(time.perf_counter() - t) * 1000:.0f}ms)")
        for c in res["candidates"][:3]:
            print(f"    {c['final_score']:.3f} {c['photo_id']}  {c['explanation_factors']} {c['explanation']}")

    if args.out:
        out = REPO_ROOT / args.out
        out.mkdir(parents=True, exist_ok=True)
        with (out / "scores.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
            w.writeheader()
            w.writerows(rows)
        np.savez_compressed(out / "features.npz", keys=np.array(keys), groups=groups, **mats)
        print(f"\n저장: {out}/scores.csv, features.npz")


if __name__ == "__main__":
    main()
