"""백본 없이 계산하는 고전 영상 특징(OpenCV/numpy). 입력은 RGB uint8 배열."""

import cv2
import numpy as np


def l2n(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float32)
    n = float(np.linalg.norm(v))
    return v / n if n > 0 else v


def resize_long(rgb: np.ndarray, long_side: int) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = long_side / max(h, w)
    if s >= 1:
        return rgb
    return cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def _lab(rgb: np.ndarray) -> np.ndarray:
    # float32 입력이면 L 0~100, a·b 약 -127~127
    return cv2.cvtColor(rgb.astype(np.float32) / 255.0, cv2.COLOR_RGB2Lab)


def _cells(h: int, w: int, grid: int):
    ys = np.linspace(0, h, grid + 1).astype(int)
    xs = np.linspace(0, w, grid + 1).astype(int)
    for i in range(grid):
        for j in range(grid):
            yield slice(ys[i], ys[i + 1]), slice(xs[j], xs[j + 1])


# ---------------------------------------------------------------- 품질

def quality_stats(rgb: np.ndarray, qcfg: dict) -> dict:
    small = resize_long(rgb, qcfg["long_side"])
    gray = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    cell_vars = [float(lap[ys, xs].var()) for ys, xs in _cells(*gray.shape, qcfg["grid"])]
    lum = _lab(small)[..., 0] / 100.0
    return {
        "sharpness": max(cell_vars),
        "mean_l": float(lum.mean()),
        "p99_l": float(np.percentile(lum, 99)),
        "bright_frac": float((lum >= qcfg["bright_l"]).mean()),
    }


def quality_rejections(stats: dict, qcfg: dict) -> list[str]:
    codes = []
    # 평균이 어두워도 밝은 점(가로등·불빛)이 조금이라도 있으면 야경으로 보고 통과
    if stats["mean_l"] < qcfg["dark_mean_l"] and stats["bright_frac"] < qcfg["dark_bright_frac"]:
        codes.append("TOO_DARK")
    if stats["sharpness"] < qcfg["blur_max_cell_var"]:
        codes.append("TOO_BLURRY")
    return codes


def quality_score(stats: dict, qcfg: dict) -> float:
    sharp = min(1.0, np.log1p(stats["sharpness"]) / np.log1p(qcfg["sharp_ref_var"]))
    bright = min(1.0, stats["p99_l"] / 0.5)
    return round(float(min(sharp, bright)), 4)


# ---------------------------------------------------------------- QR·바코드

_qr = cv2.QRCodeDetector()
_barcode = cv2.barcode.BarcodeDetector()


def detect_codes(rgb: np.ndarray) -> dict:
    """QR·바코드 디코딩 결과. detect()만으로는 나뭇잎·건물·줄무늬에 오탐이 많아(일상 사진 390장 중 37장)
    디코딩 성공 여부와 면적을 함께 본다. 바코드는 디코딩도 줄무늬에 오탐하므로 호출 측에서 CLIP 확인을 더한다."""
    gray = cv2.cvtColor(resize_long(rgb, 1024), cv2.COLOR_RGB2GRAY)
    text, points, _ = _qr.detectAndDecode(gray)
    qr_area = 0.0
    if text and points is not None:
        qr_area = float(cv2.contourArea(points.reshape(-1, 2).astype(np.float32))) / gray.size
    barcode_text = _barcode.detectAndDecode(gray)[0]
    return {"qr_decoded": bool(text), "qr_area": qr_area, "barcode_decoded": bool(barcode_text)}


# ---------------------------------------------------------------- 색

def color_vector(rgb: np.ndarray, ccfg: dict) -> np.ndarray:
    lab = _lab(resize_long(rgb, ccfg["long_side"])).reshape(-1, 3)
    r = ccfg["ab_range"]
    ab, _, _ = np.histogram2d(
        np.clip(lab[:, 1], -r, r - 1e-3), np.clip(lab[:, 2], -r, r - 1e-3),
        bins=ccfg["ab_bins"], range=[[-r, r], [-r, r]])
    l, _ = np.histogram(lab[:, 0], bins=ccfg["l_bins"], range=(0, 100))
    w = ccfg["weights"]
    # Hellinger: sqrt(히스토그램)의 코사인 = Bhattacharyya 계수
    return l2n(np.concatenate([
        w["ab"] * l2n(np.sqrt(ab.ravel())),
        w["l"] * l2n(np.sqrt(l.astype(np.float64))),
    ]))


# ---------------------------------------------------------------- 구도

def edge_orientation(rgb: np.ndarray, grid: int, bins: int, long_side: int) -> np.ndarray:
    """격자 칸별 에지 방향(0~180도) 히스토그램. 수평·수직·대각선 구조를 담는다."""
    gray = cv2.cvtColor(resize_long(rgb, long_side), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    hists = []
    for ys, xs in _cells(*gray.shape, grid):
        h, _ = np.histogram(ang[ys, xs], bins=bins, range=(0, 180), weights=mag[ys, xs])
        hists.append(h)
    return l2n(np.sqrt(np.concatenate(hists)))


def saliency_block(attn: np.ndarray, grid: int) -> np.ndarray:
    """DINO CLS 주목 지도(패치 격자) → grid×grid 평균 → 평균 0 → L2. 주 피사체 위치를 담는다."""
    pooled = cv2.resize(attn.astype(np.float32), (grid, grid), interpolation=cv2.INTER_AREA)
    pooled = pooled / max(float(pooled.sum()), 1e-8)
    return l2n(pooled.ravel() - pooled.mean())


def composition_vector(attn: np.ndarray, rgb: np.ndarray, ccfg: dict) -> np.ndarray:
    w = ccfg["weights"]
    return l2n(np.concatenate([
        w["saliency"] * saliency_block(attn, ccfg["saliency_grid"]),
        w["edges"] * edge_orientation(rgb, ccfg["edge_grid"], ccfg["edge_bins"], ccfg["edge_long_side"]),
    ]))


# ---------------------------------------------------------------- 빛

def warm_light(rgb: np.ndarray, lcfg: dict) -> float:
    """따뜻한 빛 점수 0~1. Lab a*b* 평면에서 주황(약 55°) 방향으로의 평균 투영을 시그모이드로 누른다.
    회색(중립)은 0.5, 노을·백열등·붉은 조명은 1에 가깝고, 푸른 하늘·눈·수족관은 0에 가깝다."""
    lab = _lab(resize_long(rgb, lcfg["long_side"])).reshape(-1, 3)
    lum, a, b = lab.T
    mask = lum > lcfg["min_l"]  # 너무 어두운 픽셀은 색을 믿기 어렵다
    if not mask.any():
        return 0.5
    ang = np.radians(lcfg["axis_deg"])
    proj = float((a[mask] * np.cos(ang) + b[mask] * np.sin(ang)).mean())
    return round(1.0 / (1.0 + np.exp(-(proj - lcfg["center"]) / lcfg["scale"])), 3)
