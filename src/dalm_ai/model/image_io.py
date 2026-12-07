"""원본 사진 읽기.

- 운영(Backend 연동): Backend가 작업과 함께 주는 짧게 유효한 다운로드 주소(image_url)에서 내려받는다
  (dalm_ai.http_worker → download_image). 워커는 저장소 키를 갖지 않는다.
- 개발·테스트: storage_key를 설정 storage.root 아래 로컬 파일로 읽는다(load_image).
"""

import io

from PIL import Image, ImageOps, UnidentifiedImageError

from dalm_ai.config import REPO_ROOT


class ImageDownloadError(RuntimeError):
    """주소에서 사진을 받지 못했다(네트워크, 만료된 주소, 5xx). 재시도 대상."""


class InvalidImage(ValueError):
    """받은 내용이 사진이 아니거나 너무 크다. 다시 받아도 같으므로 재시도하지 않는다."""


def _open(src) -> Image.Image:
    with Image.open(src) as img:
        img = ImageOps.exif_transpose(img)
        return img.convert("RGB")


def open_image_bytes(data: bytes) -> Image.Image:
    if not data:
        raise InvalidImage("빈 파일")
    try:
        return _open(io.BytesIO(data))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, SyntaxError) as e:
        raise InvalidImage(f"사진을 열 수 없음: {e}") from e


def download_image(url: str, *, client=None, timeout_s: float = 20, max_bytes: int = 30 * 1024 * 1024
                   ) -> Image.Image:
    """image_url에서 사진을 받아 RGB로 연다. client는 httpx.Client(상대 주소면 base_url이 있어야 함)."""
    import httpx

    own = client is None
    client = client or httpx.Client(timeout=timeout_s, follow_redirects=True)
    try:
        with client.stream("GET", url, timeout=timeout_s) as r:
            if r.status_code >= 400:
                raise ImageDownloadError(f"사진 다운로드 실패 HTTP {r.status_code}")
            buf = bytearray()
            for chunk in r.iter_bytes():
                buf += chunk
                if len(buf) > max_bytes:
                    raise InvalidImage(f"사진이 너무 큼(>{max_bytes} bytes)")
    except httpx.HTTPError as e:
        raise ImageDownloadError(f"사진 다운로드 실패: {e}") from e
    finally:
        if own:
            client.close()
    return open_image_bytes(bytes(buf))


def load_image(storage_key: str, cfg: dict) -> Image.Image:
    scfg = cfg["storage"]
    if scfg["backend"] != "local":
        raise NotImplementedError(f"지원하지 않는 storage backend: {scfg['backend']}")

    root = (REPO_ROOT / scfg["root"]).resolve()
    path = (root / storage_key).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"storage 루트 밖 경로: {storage_key}")
    # 없는 파일은 FileNotFoundError로 올라가 작업 실패 → Backend 재시도
    return _open(path)
