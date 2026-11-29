"""scene 벡터 후보 백본 비교.

1. 팀 일상 사진: CPU 사진당 지연, 주제 P@5(하위 폴더 이름을 주제로 쓰는 약한 정답, 예: <팀원>/노을)
2. Totally Looks Like(TLL, 사람이 "닮았다"고 짝지은 6,016쌍): 왼쪽 사진으로 오른쪽 6,016장을 검색해 짝의 Recall@K

    uv run python scripts/compare_scene.py --topic-root <주제별 하위 폴더가 있는 폴더>   # 팀 사진
    uv run python scripts/compare_scene.py --tll data/external/tll --device mps
    uv run python scripts/compare_scene.py --models clip_b16,dreamsim_ensemble

TLL은 공식 페이지(https://sites.google.com/view/totally-looks-like-dataset)의 left.zip·right.zip을 받아
data/external/tll/left, right에 푼다. 임베딩은 --out에 저장하고 다시 돌리면 캐시를 쓴다. TLL 원본은 커밋하지 않는다(data/는 .gitignore).
"""

import argparse
import time
import unicodedata
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageOps

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".heic"}
REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- 후보 백본: f(이미지 목록) → (B, D) 텐서

def hf_clip(name, device):
    from transformers import CLIPModel, CLIPProcessor
    m, p = CLIPModel.from_pretrained(name).eval().to(device), CLIPProcessor.from_pretrained(name)
    return lambda imgs: m.get_image_features(**p(images=imgs, return_tensors="pt").to(device)).pooler_output


def hf_siglip(name, device):
    from transformers import AutoModel, AutoProcessor
    m, p = AutoModel.from_pretrained(name).eval().to(device), AutoProcessor.from_pretrained(name)

    def f(imgs):
        out = m.get_image_features(**p(images=imgs, return_tensors="pt").to(device))
        return out.pooler_output if hasattr(out, "pooler_output") else out
    return f


def hf_dino_cls(name, device):
    from transformers import AutoImageProcessor, AutoModel
    m, p = AutoModel.from_pretrained(name).eval().to(device), AutoImageProcessor.from_pretrained(name)
    return lambda imgs: m(**p(images=imgs, return_tensors="pt").to(device)).last_hidden_state[:, 0]


def dreamsim_model(kind, device):
    from dreamsim import dreamsim
    cache = Path.home() / ".cache" / "dreamsim"
    m, pre = dreamsim(pretrained=True, device=device, cache_dir=str(cache), dreamsim_type=kind)
    m.eval()
    return lambda imgs: m.embed(torch.cat([pre(im) for im in imgs]).to(device))


CANDIDATES = {
    "clip_b16": lambda d: hf_clip("openai/clip-vit-base-patch16", d),
    "siglip2_b16": lambda d: hf_siglip("google/siglip2-base-patch16-224", d),
    "dinov2_s_cls": lambda d: hf_dino_cls("facebook/dinov2-with-registers-small", d),
    "dreamsim_open_clip_b32": lambda d: dreamsim_model("open_clip_vitb32", d),
    "dreamsim_dinov2_b14": lambda d: dreamsim_model("dinov2_vitb14", d),
    "dreamsim_synclr_b16": lambda d: dreamsim_model("synclr_vitb16", d),
    "dreamsim_ensemble": lambda d: dreamsim_model("ensemble", d),
}


def embed_all(f, imgs, batch):
    rows = []
    with torch.inference_mode():
        for i in range(0, len(imgs), batch):
            rows.append(f(imgs[i:i + batch]).float().cpu().numpy())
    emb = np.concatenate(rows)
    return emb / np.linalg.norm(emb, axis=1, keepdims=True)


def load(path: Path, max_side: int) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
        im.thumbnail((max_side, max_side), Image.BICUBIC)
        return im


# ---------------------------------------------------------------- 지표

def topic_precision(emb: np.ndarray, topics: np.ndarray, k: int = 5) -> float:
    """주제가 있는 사진끼리만 검색했을 때 상위 k개 중 같은 주제 비율."""
    idx = np.where(topics != "")[0]
    e = emb[idx]
    sims = e @ e.T
    np.fill_diagonal(sims, -np.inf)
    top = np.argsort(-sims, axis=1)[:, :k]
    t = topics[idx]
    return float((t[top] == t[:, None]).mean())


def pair_ranks(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """왼쪽 i의 짝(오른쪽 i)이 오른쪽 전체에서 몇 번째인지(0부터)."""
    sims = left @ right.T
    return (sims > np.diag(sims)[:, None]).sum(axis=1)


def face_mask(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """TLL의 약 30%는 사람 얼굴 쌍이다. 일상 사진과 가까운 부분만 따로 보려고, CLIP B/16 임베딩에
    zero-shot으로 '사람 얼굴 사진'이 가장 높은 쪽이 하나라도 있는 쌍을 얼굴 쌍으로 본다."""
    from transformers import CLIPModel, CLIPProcessor
    name = "openai/clip-vit-base-patch16"
    m, p = CLIPModel.from_pretrained(name).eval(), CLIPProcessor.from_pretrained(name)
    prompts = ["a close-up photo of a person's face", "a photo of a celebrity", "a photo of an animal",
               "a photo of an object", "a cartoon character", "a landscape or a building", "food"]
    with torch.inference_mode():
        t = m.get_text_features(**p(text=prompts, return_tensors="pt", padding=True)).pooler_output
    t = (t / t.norm(dim=-1, keepdim=True)).numpy()
    is_face = lambda e: np.isin((e @ t.T).argmax(1), [0, 1])
    return is_face(left) | is_face(right)


# ---------------------------------------------------------------- 실행

def run_team(args, names):
    from pillow_heif import register_heif_opener
    register_heif_opener()
    root = (REPO / args.root).resolve()
    out = REPO / args.out
    out.mkdir(parents=True, exist_ok=True)
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in EXTS)
    keys = [unicodedata.normalize("NFC", str(p.relative_to(root))) for p in paths]
    topic_root = unicodedata.normalize("NFC", args.topic_root)
    topics = np.array([Path(k).parts[1] if topic_root and len(Path(k).parts) > 2 and Path(k).parts[0] == topic_root
                       else "" for k in keys])
    print(f"팀 사진 {len(keys)}장, 주제 정답 {int((topics != '').sum())}장 ({len(set(topics) - {''})}종)")
    imgs = [load(p, args.max_side) for p in paths]

    print(f"\n{'model':24s} {'dim':>5s} {'P@5':>6s} {'p50ms':>6s} {'p95ms':>6s} {'load s':>6s} {'cos p50':>8s} {'p99':>6s}")
    for name in names:
        cache = out / f"{name}.npz"
        if cache.exists():
            z = np.load(cache)
            emb, ms, load_s = z["emb"], z["ms"], float(z["load_s"])
        else:
            t = time.perf_counter()
            f = CANDIDATES[name]("cpu")
            load_s = time.perf_counter() - t
            with torch.inference_mode():
                for im in imgs[:3]:
                    f([im])  # 예열
                rows, ms = [], []
                for im in imgs:  # 워커처럼 사진 1장씩 CPU에서
                    t = time.perf_counter()
                    rows.append(f([im])[0].float().cpu().numpy())
                    ms.append((time.perf_counter() - t) * 1000)
            emb = np.stack(rows)
            emb /= np.linalg.norm(emb, axis=1, keepdims=True)
            ms = np.array(ms)
            np.savez_compressed(cache, emb=emb, ms=ms, load_s=load_s, keys=np.array(keys))
            del f
        cos = (emb @ emb.T)[np.triu_indices(len(keys), 1)]
        p5 = topic_precision(emb, topics) if (topics != "").any() else float("nan")
        print(f"{name:24s} {emb.shape[1]:5d} {p5:6.3f} {np.median(ms):6.0f} "
              f"{np.percentile(ms, 95):6.0f} {load_s:6.1f} {np.percentile(cos, 50):8.3f} {np.percentile(cos, 99):6.3f}")


def run_tll(args, names):
    root = (REPO / args.tll).resolve()
    out = REPO / args.out / "tll"
    out.mkdir(parents=True, exist_ok=True)
    files = sorted(p.name for p in (root / "left").glob("*.jpg"))
    left_paths = [root / "left" / n for n in files]
    right_paths = [root / "right" / n for n in files]
    imgs = None
    faces = None

    print(f"\n{'model':24s} | {'전체 R@1':>8s} {'R@10':>6s} {'R@50':>6s} {'중앙순위':>7s} | {'얼굴없음 R@1':>11s} {'R@10':>6s} {'R@50':>6s}")
    for name in names:
        cache = out / f"{name}.npz"
        if cache.exists():
            z = np.load(cache)
            le, re_ = z["left"], z["right"]
        else:
            if imgs is None:
                imgs = ([load(p, 320) for p in left_paths], [load(p, 320) for p in right_paths])
            f = CANDIDATES[name](args.device)
            le, re_ = embed_all(f, imgs[0], args.batch), embed_all(f, imgs[1], args.batch)
            np.savez_compressed(cache, left=le, right=re_)
            del f
        if faces is None:
            if name != "clip_b16":
                raise SystemExit("얼굴 쌍 구분에 clip_b16 임베딩이 필요하다: --models clip_b16,... 순서로 실행")
            faces = face_mask(le, re_)
            print(f"TLL {len(files)}쌍 (얼굴 {int(faces.sum())}쌍, 얼굴 없음 {int((~faces).sum())}쌍)")
        # 짝 방향이 정해져 있지 않으므로 왼→오, 오→왼 평균
        r_all = np.concatenate([pair_ranks(le, re_), pair_ranks(re_, le)])
        nf = ~faces
        r_nf = np.concatenate([pair_ranks(le[nf], re_[nf]), pair_ranks(re_[nf], le[nf])])
        rk = lambda r, k: (r < k).mean()
        print(f"{name:24s} | {rk(r_all, 1):8.3f} {rk(r_all, 10):6.3f} {rk(r_all, 50):6.3f} {np.median(r_all) + 1:7.0f} | "
              f"{rk(r_nf, 1):11.3f} {rk(r_nf, 10):6.3f} {rk(r_nf, 50):6.3f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/dataset")
    ap.add_argument("--out", default="runs/compare")
    ap.add_argument("--models", default=",".join(CANDIDATES))
    ap.add_argument("--max-side", type=int, default=512)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--topic-root", default="", help="하위 폴더 이름을 주제 정답으로 쓸 폴더(root 기준). 없으면 P@5 생략")
    ap.add_argument("--tll", help="TLL 폴더(left/, right/). 주면 팀 사진 대신 TLL을 평가")
    ap.add_argument("--device", default="cpu", help="TLL 임베딩 계산 장치(cpu | mps | cuda)")
    ap.add_argument("--batch", type=int, default=32)
    args = ap.parse_args()
    if args.threads:
        torch.set_num_threads(args.threads)
    names = args.models.split(",")
    if args.tll:
        run_tll(args, names)
    else:
        run_team(args, names)


if __name__ == "__main__":
    main()
