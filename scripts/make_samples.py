"""동작 확인용 샘플 사진을 data/storage/samples/ 에 만든다(scikit-image 내장 사진 + 합성 변형).

    uv run python scripts/make_samples.py
"""

from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from skimage import data

OUT = Path(__file__).resolve().parents[1] / "data" / "storage" / "samples"


def to_45(rgb: np.ndarray) -> np.ndarray:
    """4:5 비율로 가운데 자른다(앱 업로드 규격)."""
    h, w = rgb.shape[:2]
    if w / h > 4 / 5:
        nw = int(h * 4 / 5)
        x = (w - nw) // 2
        return rgb[:, x:x + nw]
    nh = int(w * 5 / 4)
    y = (h - nh) // 2
    return rgb[y:y + nh]


def rgb(img: np.ndarray) -> np.ndarray:
    return np.stack([img] * 3, -1) if img.ndim == 2 else img[..., :3]


def save(name: str, arr: np.ndarray) -> None:
    Image.fromarray(np.ascontiguousarray(arr)).save(OUT / f"{name}.jpg", quality=92)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    photos = {
        "astronaut": data.astronaut(), "coffee": data.coffee(), "chelsea_cat": data.chelsea(),
        "rocket": data.rocket(), "motorcycle": data.stereo_motorcycle()[0],
    }
    for name, img in photos.items():
        save(name, to_45(rgb(img)))

    coffee = to_45(data.coffee())
    save("coffee_dark", (coffee * 0.04).astype(np.uint8))
    save("coffee_blurry", cv2.GaussianBlur(coffee, (0, 0), 8))
    save("coffee_bokeh", np.concatenate([coffee[: coffee.shape[0] // 2],
                                         cv2.GaussianBlur(coffee[coffee.shape[0] // 2:], (0, 0), 8)]))
    save("page_text", to_45(rgb(data.page())))

    qr = cv2.QRCodeEncoder.create().encode("https://example.com/coupon")
    qr = cv2.resize(qr, (240, 240), interpolation=cv2.INTER_NEAREST)
    canvas = coffee.copy()
    canvas[40:280, 40:280] = rgb(qr)
    save("coffee_qr", canvas)
    print(f"{len(list(OUT.glob('*.jpg')))}장 → {OUT}")


if __name__ == "__main__":
    main()
