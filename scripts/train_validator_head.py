"""적합성 검사 분류 헤드 학습: CLIP 이미지 임베딩(512) 위 선형 분류기(다항 로지스틱 회귀).

zero-shot(프롬프트 비교)은 학습 없이 동작하지만 글자 없는 광고처럼 프롬프트로 설명하기 어려운 사진을 놓친다.
같은 CLIP 임베딩에 작은 선형 헤드를 학습해 zero-shot 판정에 더한다(둘 중 하나라도 걸리면 거절). 백본은 고정.

데이터(폴더 이름 = 정답, scripts/fetch_validator_eval.py로 받음)
  - 양성: SCREENSHOT(Rico·WebSight), TEXT_DOMINANT(FUNSD 서류·CORD 영수증), ADVERTISEMENT(Pitt Ads)
  - 음성: PASSED(COCO 일상 사진) + 팀 일상 사진(--team, 사람별 폴더)
학습은 seed 0 세트, 보고는 seed 1 세트(겹치는 파일 제외)와 팀 사진 사람별 교차검증.

    uv run python scripts/train_validator_head.py --team data/dataset
"""

import argparse
import copy
import json
import unicodedata
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

from dalm_ai.config import REPO_ROOT, load_config

CLASSES = ["PASSED", "SCREENSHOT", "TEXT_DOMINANT", "ADVERTISEMENT"]
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}
OUT = REPO_ROOT / "runs" / "validator_head"


def embed_folder(bb, root: Path, max_side: int, cache: Path):
    """root 아래 사진의 CLIP 임베딩. 키는 root 기준 상대 경로(NFC)."""
    if cache.exists():
        z = np.load(cache)
        return list(z["keys"]), z["emb"]
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    keys, rows = [], []
    for i, p in enumerate(paths):
        with Image.open(p) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side), Image.BICUBIC)  # 워커(Engine.photo)와 같은 전처리
        rows.append(bb.clip_image(im))
        keys.append(unicodedata.normalize("NFC", str(p.relative_to(root))))
        if (i + 1) % 200 == 0:
            print(f"  {root.name} {i + 1}/{len(paths)}", flush=True)
    emb = np.stack(rows).astype(np.float32)
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, keys=np.array(keys), emb=emb)
    return keys, emb


def label_of(key: str) -> int:
    return CLASSES.index(key.split("/")[0])


def train(x, y, l2: float, steps: int = 500):
    """클래스 균형 가중 다항 로지스틱 회귀. (W (C,D), b (C,))"""
    x, y = torch.from_numpy(x), torch.from_numpy(y)
    counts = torch.bincount(y, minlength=len(CLASSES)).float()
    cw = counts.sum() / (len(CLASSES) * counts.clamp(min=1))
    W = torch.zeros(len(CLASSES), x.shape[1], requires_grad=True)
    b = torch.zeros(len(CLASSES), requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        # 임베딩은 L2 정규화돼 있어 로짓 크기가 작다 → 온도 대신 W가 커지도록 둔다
        loss = torch.nn.functional.cross_entropy(x @ W.T + b, y, weight=cw) + l2 * (W ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach().numpy(), b.detach().numpy()


def probs(W, b, x):
    z = x @ W.T + b
    z = np.exp(z - z.max(axis=1, keepdims=True))
    return z / z.sum(axis=1, keepdims=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "v0.yaml"))
    ap.add_argument("--train", default="data/external/validator")
    ap.add_argument("--heldout", default="data/external/validator-heldout")
    ap.add_argument("--team", default="data/dataset", help="팀 일상 사진(첫 단계 폴더 = 사람)")
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--threshold", type=float, default=0.5, help="거절 클래스 확률이 이 이상이면 거절")
    ap.add_argument("--save", help="학습한 헤드를 저장할 .npz 경로(예: weights/validator_head.npz)")
    args = ap.parse_args()

    from pillow_heif import register_heif_opener
    register_heif_opener()
    from dalm_ai.model.backbones import Backbones
    cfg = copy.deepcopy(load_config(args.config))
    cfg["backbones"].pop("scene", None)  # CLIP만 필요
    bb = Backbones(cfg)
    max_side = cfg["runtime"]["max_side"]

    tk, tx = embed_folder(bb, REPO_ROOT / args.train, max_side, OUT / "emb_train.npz")
    hk, hx = embed_folder(bb, REPO_ROOT / args.heldout, max_side, OUT / "emb_heldout.npz")
    mk, mx = embed_folder(bb, REPO_ROOT / args.team, max_side, OUT / "emb_team.npz")
    ty = np.array([label_of(k) for k in tk])
    seen = {k.split("/")[-1] for k in tk}
    keep = np.array([k.split("/")[-1] not in seen for k in hk])  # 학습 세트와 겹치는 사진 제외
    hk, hx = [k for k, m in zip(hk, keep) if m], hx[keep]
    hy = np.array([label_of(k) for k in hk])
    member = np.array([k.split("/")[0] for k in mk])
    print(f"학습 {len(tk)}장 {dict(zip(CLASSES, np.bincount(ty, minlength=4).tolist()))}, "
          f"확인용 {len(hk)}장 {dict(zip(CLASSES, np.bincount(hy, minlength=4).tolist()))}, 팀 {len(mk)}장")

    t = args.threshold
    reject = lambda p: p[:, 1:].max(axis=1) >= t

    # 팀 사진 오차단: 사람별로 한 명씩 빼고 학습 → 뺀 사람 사진에서 측정
    fp, worst = 0, []
    for m in sorted(set(member)):
        tr = member != m
        W, b = train(np.concatenate([tx, mx[tr]]), np.concatenate([ty, np.zeros(tr.sum(), int)]), args.l2)
        p = probs(W, b, mx[~tr])
        fp += int(reject(p).sum())
        worst += [(float(p[i, 1:].max()), mk[j]) for i, j in enumerate(np.where(~tr)[0])]
    worst.sort(reverse=True)
    print(f"\n팀 사진 오차단(사람별 교차검증): {fp}/{len(mk)}  최고 점수 상위 3: "
          + ", ".join(f"{s:.2f}" for s, _ in worst[:3]))

    # 최종 헤드: 학습 세트 + 팀 사진 전부
    W, b = train(np.concatenate([tx, mx]), np.concatenate([ty, np.zeros(len(mx), int)]), args.l2)
    p = probs(W, b, hx)
    pred_rej = reject(p)
    print(f"\n확인용 세트 (임계값 {t})")
    sources = np.array([k.split("/")[-1].rsplit("_", 1)[0] for k in hk])
    for c in range(len(CLASSES)):
        for src in sorted(set(sources[hy == c])):
            m = (hy == c) & (sources == src)
            rate = pred_rej[m].mean()
            what = "오차단" if c == 0 else "거절"
            print(f"  {CLASSES[c]:14s} {src:20s} n={m.sum():3d} {what} {rate:.3f}")
    print(f"  거절해야 할 사진 전체 재현율 {pred_rej[hy > 0].mean():.3f}, 일상 사진 오차단 {pred_rej[hy == 0].mean():.3f}")

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "heldout_probs.npz", keys=np.array(hk), probs=p)
    if args.save:
        path = REPO_ROOT / args.save
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, W=W.astype(np.float32), b=b.astype(np.float32), classes=np.array(CLASSES),
                            meta=json.dumps({"backbone": cfg["backbones"]["clip"], "l2": args.l2,
                                             "train": args.train, "n_train": int(len(tx) + len(mx))}))
        print(f"\n저장: {path}")


if __name__ == "__main__":
    main()
