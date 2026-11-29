"""storage_key로 원본 사진을 읽는다. Object Storage 접근 방식은 Backend와 합의 전."""

from pathlib import Path

from PIL import Image, ImageOps

from dalm_ai.config import REPO_ROOT


def load_image(storage_key: str, cfg: dict) -> Image.Image:
    scfg = cfg["storage"]
    if scfg["backend"] != "local":
        raise NotImplementedError(f"지원하지 않는 storage backend: {scfg['backend']}")

    root = (REPO_ROOT / scfg["root"]).resolve()
    path = (root / storage_key).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"storage 루트 밖 경로: {storage_key}")
    # 없는 파일은 FileNotFoundError로 올라가 작업 실패 → Backend 재시도
    with Image.open(path) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")
