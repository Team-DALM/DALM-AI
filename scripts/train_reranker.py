"""재정렬 가중치 학습: Totally Looks Like(사람이 "닮았다"고 짝지은 6,016쌍)로 다섯 요소 가중치를 정한다.

배포 흐름을 그대로 흉내 낸다. Backend가 scene 벡터로 상위 50개를 고르면 AI가 다섯 요소 점수로 다시 줄 세운다.
그래서 "scene 상위 50개 안의 진짜 짝 vs 나머지 후보" 쌍으로 학습한다(계획서의 P = σ(w·(s_A − s_B))).

    uv run python scripts/train_reranker.py features --tll data/external/tll --device mps   # 특징 계산(캐시)
    uv run python scripts/train_reranker.py fit                                            # 학습·평가

가중치는 0 이상, 합 1로 정규화해 configs/v0.yaml reranker.weights에 옮긴다(final_score가 0~1을 유지).
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from dalm_ai.config import REPO_ROOT, load_config
from dalm_ai.contracts import ELEMENTS
from dalm_ai.model.service import soft_score

OUT = REPO_ROOT / "runs" / "reranker"
FACE_PROMPTS = ("a close-up photo of a person's face", "a photo of a celebrity", "a photo of an animal",
                "a photo of an object", "a cartoon character", "a landscape or a building", "food")


# ---------------------------------------------------------------- 특징

def features(args, cfg) -> None:
    from dalm_ai.model.service import Engine
    from dalm_ai.model.store import MemoryFeatureStore

    cfg["runtime"]["device"] = args.device
    cfg["runtime"]["cache_size"] = 1
    cfg["storage"]["root"] = str((REPO_ROOT / args.tll).resolve())
    eng = Engine(cfg, store=MemoryFeatureStore())
    names = sorted(p.name for p in (Path(cfg["storage"]["root"]) / "left").glob("*.jpg"))
    OUT.mkdir(parents=True, exist_ok=True)
    for side in ("left", "right"):
        cache = OUT / f"tll_{side}.npz"
        if cache.exists():
            continue
        vecs = {e: [] for e in ELEMENTS}
        labels, face = [], []
        t = time.perf_counter()
        for i, n in enumerate(names):
            photo = eng.photo(f"{side}/{n}", f"{side}/{n}")
            v, lab, _ = eng.encode(photo)
            for e in ELEMENTS:
                vecs[e].append(np.asarray(v[e], dtype=np.float32))
            labels.append(lab)
            face.append(int(eng.bb.zero_shot(photo.clip, FACE_PROMPTS, 100.0).argmax()) in (0, 1))
            if (i + 1) % 500 == 0:
                print(f"  {side} {i + 1}/{len(names)} ({time.perf_counter() - t:.0f}s)", flush=True)
        np.savez_compressed(cache, names=np.array(names), face=np.array(face),
                            labels=np.array([json.dumps(x) for x in labels]),
                            **{e: np.stack(vecs[e]) for e in ELEMENTS})
        print(f"저장: {cache}", flush=True)


# ---------------------------------------------------------------- 학습·평가

def mapped(cos: np.ndarray, rng: list[float]) -> np.ndarray:
    return soft_score(cos, *rng)


def candidate_scores(Q, G, queries, cfg, k):
    """각 질의의 scene 상위 k개 후보와 요소별 점수 (len(queries), k, 5), 후보 인덱스 (len(queries), k)."""
    ranges = cfg["reranker"]["cosine_range"]
    scene = Q["scene"][queries] @ G["scene"].T
    top = np.argsort(-scene, axis=1)[:, :k]
    s = np.zeros((len(queries), k, len(ELEMENTS)), dtype=np.float32)
    for j, e in enumerate(ELEMENTS):
        for qi, q in enumerate(queries):
            s[qi, :, j] = mapped(G[e][top[qi]] @ Q[e][q], ranges[e])
    return s, top


def rank_of_true(s, top, queries, w):
    """진짜 짝(같은 인덱스)의 재정렬 후 순위(0부터). 동점은 절반씩 앞선 것으로 친다. 후보 밖이면 k."""
    final = s @ w
    out = []
    for qi, q in enumerate(queries):
        hit = np.where(top[qi] == q)[0]
        if len(hit) == 0:
            out.append(float(top.shape[1]))
        else:
            v = final[qi, hit[0]]
            out.append(float((final[qi] > v).sum() + 0.5 * ((final[qi] == v).sum() - 1)))
    return np.array(out)


def fit_weights(s, top, queries, l2=1e-3, steps=300):
    """scene 상위 k 안에 진짜 짝이 있는 질의만 써서, (짝 − 다른 후보) 점수 차이에 대한 로지스틱 손실을 최소화.
    w = softplus(u)로 0 이상을 보장하고 마지막에 합 1로 정규화."""
    diffs = []
    for qi, q in enumerate(queries):
        hit = np.where(top[qi] == q)[0]
        if len(hit):
            pos = s[qi, hit[0]]
            neg = np.delete(s[qi], hit[0], axis=0)
            diffs.append(pos[None, :] - neg)
    d = torch.from_numpy(np.concatenate(diffs))
    u = torch.zeros(d.shape[1], requires_grad=True)
    opt = torch.optim.LBFGS([u], max_iter=steps, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        w = torch.nn.functional.softplus(u)
        loss = torch.nn.functional.softplus(-(d @ w)).mean() + l2 * (w ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    w = torch.nn.functional.softplus(u).detach().numpy()
    return w / w.sum(), len(diffs)


def fit(args, cfg) -> None:
    # NpzFile은 키를 읽을 때마다 압축을 다시 푼다 → 한 번에 메모리로
    L, R = (dict(np.load(OUT / f"tll_{side}.npz")) for side in ("left", "right"))
    n = len(L["names"])
    face = L["face"] | R["face"]
    rng = np.random.default_rng(0)
    perm = rng.permutation(n)
    test = np.sort(perm[: n // 5])
    train = np.sort(perm[n // 5:])
    if args.no_face_train:
        train = train[~face[train]]
    print(f"TLL {n}쌍: 학습 {len(train)}쌍, 평가 {len(test)}쌍(얼굴 없음 {int((~face[test]).sum())}쌍), 후보 k={args.k}")

    # 짝은 방향이 없으므로 왼→오, 오→왼 둘 다 질의로 쓴다
    def both(idx):
        a = candidate_scores(L, R, idx, cfg, args.k)
        b = candidate_scores(R, L, idx, cfg, args.k)
        return np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]]), np.concatenate([idx, idx])

    s_tr, top_tr, q_tr = both(train)
    w, used = fit_weights(s_tr, top_tr, q_tr, l2=args.l2)
    print(f"학습 질의 {len(q_tr)}개 중 scene 상위 {args.k} 안에 짝이 있는 {used}개 사용")

    s_te, top_te, q_te = both(test)
    nf = ~np.concatenate([face[test], face[test]])
    cands = {
        "scene만": np.eye(len(ELEMENTS))[ELEMENTS.index("scene")],
        "동일 가중(현재)": np.array([cfg["reranker"]["weights"][e] for e in ELEMENTS]),
        "학습 가중": w,
    }
    print(f"\n{'':18s} | {'전체 R@1':>8s} {'R@5':>6s} {'R@10':>6s} | {'얼굴없음 R@1':>11s} {'R@5':>6s} {'R@10':>6s}")
    for name, wv in cands.items():
        r = rank_of_true(s_te, top_te, q_te, wv)
        f = lambda m, k: (r[m] < k).mean()
        allm = np.ones_like(nf)
        print(f"{name:18s} | {f(allm, 1):8.3f} {f(allm, 5):6.3f} {f(allm, 10):6.3f} | "
              f"{f(nf, 1):11.3f} {f(nf, 5):6.3f} {f(nf, 10):6.3f}")
    print("\n학습 가중:", {e: round(float(x), 3) for e, x in zip(ELEMENTS, w)})
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "weights.json").write_text(json.dumps({e: float(x) for e, x in zip(ELEMENTS, w)}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["features", "fit"])
    ap.add_argument("--config", default=str(REPO_ROOT / "configs" / "v0.yaml"))
    ap.add_argument("--tll", default="data/external/tll")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--k", type=int, default=50, help="Backend가 넘기는 후보 수")
    ap.add_argument("--l2", type=float, default=1e-3)
    ap.add_argument("--no-face-train", action="store_true", help="얼굴 쌍을 빼고 학습")
    args = ap.parse_args()
    cfg = load_config(args.config)
    {"features": features, "fit": fit}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
