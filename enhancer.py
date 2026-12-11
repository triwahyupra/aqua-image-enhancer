"""Classical underwater image enhancement: color correction, CLAHE, gamma.

Pipeline:  input -> color correction -> CLAHE -> gamma -> enhanced image
No model training is involved; everything is plain OpenCV / NumPy.
"""
from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

# ---- parameters ------------------------------------------------------------
WB_NONE = "none"
WB_GRAY_WORLD = "gray_world"
WB_UNDERWATER = "underwater"
WB_METHODS = (WB_UNDERWATER, WB_GRAY_WORLD, WB_NONE)
WB_LABELS = {
    WB_UNDERWATER: "Red compensation + gray world",
    WB_GRAY_WORLD: "Gray world",
    WB_NONE: "Off",
}

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class Params:
    wb_method: str = WB_UNDERWATER
    wb_strength: float = 1.0  # 0 = keep original colors, 1 = fully corrected
    clip_limit: float = 2.0   # CLAHE contrast limit, 0 turns CLAHE off
    tile_size: int = 8        # CLAHE tile grid is tile_size x tile_size
    gamma: float = 1.1        # above 1 brightens, below 1 darkens


PRESETS = {
    "Balanced": Params(WB_UNDERWATER, 0.85, 2.0, 8, 1.1),
    "Deep blue": Params(WB_UNDERWATER, 1.0, 2.5, 8, 1.2),
    "Turbid green": Params(WB_GRAY_WORLD, 0.8, 3.0, 8, 1.0),
    "Gentle": Params(WB_GRAY_WORLD, 0.5, 1.5, 8, 1.0),
}


# ---- processing steps ------------------------------------------------------
def gray_world(img: np.ndarray, max_gain: float = 3.0) -> np.ndarray:
    """Scale each channel so the channel means match (gray-world assumption).

    The gain is capped so a nearly empty channel is not amplified into noise.
    """
    f = img.astype(np.float32)
    means = f.reshape(-1, 3).mean(axis=0)  # B, G, R
    gain = np.clip(means.mean() / np.maximum(means, 1e-6), 1 / max_gain, max_gain)
    return np.clip(f * gain + 0.5, 0, 255).astype(np.uint8)


def compensate_red(img: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    """Restore the red channel, which water absorbs first.

    Based on the red-compensation idea of Ancuti et al. (IEEE TIP, 2018):
    R' = R + alpha * (mean(G) - mean(R)) * (1 - R) * G, with values in 0..1.
    Only applied when red is weaker than green.
    """
    f = img.astype(np.float32) / 255.0
    b, g, r = f[..., 0], f[..., 1], f[..., 2]
    delta = max(float(g.mean() - r.mean()), 0.0)
    r2 = np.clip(r + alpha * delta * (1 - r) * g, 0, 1)
    out = np.stack([b, g, r2], axis=-1)
    return (out * 255 + 0.5).astype(np.uint8)


def white_balance(img: np.ndarray, method: str = WB_UNDERWATER, strength: float = 1.0) -> np.ndarray:
    strength = float(np.clip(strength, 0.0, 1.0))
    if method == WB_NONE or strength == 0:
        return img.copy()
    if method == WB_GRAY_WORLD:
        corrected = gray_world(img)
    elif method == WB_UNDERWATER:
        corrected = gray_world(compensate_red(img))
    else:
        raise ValueError(f"Unknown color correction method: {method}")
    return cv2.addWeighted(img, 1 - strength, corrected, strength, 0)


def apply_clahe(img: np.ndarray, clip_limit: float = 2.0, tile_size: int = 8) -> np.ndarray:
    """CLAHE on the lightness channel only, so colors are not shifted."""
    if clip_limit <= 0:
        return img.copy()
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    tile = max(int(tile_size), 1)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(tile, tile))
    return cv2.cvtColor(cv2.merge((clahe.apply(l), a, b)), cv2.COLOR_LAB2BGR)


def adjust_gamma(img: np.ndarray, gamma: float = 1.0) -> np.ndarray:
    """out = in ** (1 / gamma). Above 1 brightens, below 1 darkens."""
    if gamma <= 0:
        raise ValueError("gamma must be greater than 0")
    if abs(gamma - 1.0) < 1e-6:
        return img.copy()
    lut = (np.arange(256) / 255.0) ** (1.0 / gamma) * 255.0
    return cv2.LUT(img, np.clip(lut + 0.5, 0, 255).astype(np.uint8))


def enhance_steps(img: np.ndarray, params: Params = Params()) -> dict:
    """Run the pipeline and keep every intermediate image."""
    wb = white_balance(img, params.wb_method, params.wb_strength)
    clahe = apply_clahe(wb, params.clip_limit, params.tile_size)
    final = adjust_gamma(clahe, params.gamma)
    return {
        "Original": img,
        "1. Color correction": wb,
        "2. CLAHE": clahe,
        "3. Gamma (final)": final,
    }


def enhance(img: np.ndarray, params: Params = Params()) -> np.ndarray:
    return enhance_steps(img, params)["3. Gamma (final)"]


# ---- image helpers ---------------------------------------------------------
def resize_max(img: np.ndarray, max_side: int) -> np.ndarray:
    h, w = img.shape[:2]
    if max(h, w) <= max_side:
        return img
    scale = max_side / max(h, w)
    return cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def decode_image(data: bytes):
    """Bytes -> BGR image, or None if the data is not a readable image."""
    arr = np.frombuffer(data, dtype=np.uint8)
    if arr.size == 0:
        return None
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)


def encode_image(img: np.ndarray, fmt: str = "png", quality: int = 95) -> bytes:
    ext = {"png": ".png", "jpg": ".jpg", "jpeg": ".jpg"}[fmt.lower()]
    flags = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext == ".jpg" else []
    ok, buf = cv2.imencode(ext, img, flags)
    if not ok:
        raise ValueError("Could not encode the image")
    return buf.tobytes()


def split_view(before: np.ndarray, after: np.ndarray, position: float = 0.5) -> np.ndarray:
    """Original on the left, enhanced on the right, divided by a white line."""
    if before.shape != after.shape:
        raise ValueError("Images must have the same size")
    h, w = before.shape[:2]
    x = int(np.clip(position, 0.0, 1.0) * w)
    out = after.copy()
    out[:, :x] = before[:, :x]
    if 0 < x < w:
        cv2.line(out, (x, 0), (x, h - 1), (255, 255, 255), max(2, w // 400))

    scale = max(0.5, w / 1000)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def label(text, org_x):
        (tw, th), _ = cv2.getTextSize(text, font, scale, 2)
        org_x = org_x(tw)
        cv2.putText(out, text, (org_x, th + 10), font, scale, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(out, text, (org_x, th + 10), font, scale, (255, 255, 255), 2, cv2.LINE_AA)
        return tw

    if x > 160 * scale:
        label("ORIGINAL", lambda tw: 10)
    if w - x > 160 * scale:
        label("ENHANCED", lambda tw: w - tw - 10)
    return out


# ---- metrics ---------------------------------------------------------------
METRIC_LABELS = {
    "brightness": "Brightness (L, 0-100)",
    "contrast": "Contrast (L std dev)",
    "color_cast": "Color cast (lower is more neutral)",
    "red_mean": "Mean red (0-255)",
}


def image_metrics(img: np.ndarray) -> dict:
    """Simple numbers that show what the enhancement changed.

    color_cast is the distance of the average color from neutral gray in the
    LAB a/b plane. Underwater photos have a strong blue or green cast, so a
    successful correction lowers it.
    """
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB).astype(np.float32)
    lum = lab[..., 0] * 100 / 255
    cast = np.hypot(lab[..., 1].mean() - 128, lab[..., 2].mean() - 128)
    return {
        "brightness": round(float(lum.mean()), 1),
        "contrast": round(float(lum.std()), 1),
        "color_cast": round(float(cast), 1),
        "red_mean": round(float(img[..., 2].mean()), 1),
    }


def channel_histograms(img: np.ndarray, bins: int = 64) -> pd.DataFrame:
    """Share of pixels per intensity bin for each color channel."""
    data = {}
    for name, idx in (("Red", 2), ("Green", 1), ("Blue", 0)):
        hist, _ = np.histogram(img[..., idx], bins=bins, range=(0, 256))
        data[name] = hist / hist.sum() * 100
    centers = (np.arange(bins) + 0.5) * 256 / bins
    return pd.DataFrame(data, index=centers.round().astype(int))


# ---- batch processing ------------------------------------------------------
@dataclass
class BatchItem:
    name: str
    output_name: str
    before: dict | None = None
    after: dict | None = None
    data: bytes | None = None
    error: str | None = None


def _output_names(names, fmt: str) -> list:
    ext = "jpg" if fmt.lower() in ("jpg", "jpeg") else "png"
    used, result = set(), []
    for name in names:
        stem = Path(name).stem or "image"
        candidate, n = f"{stem}_enhanced.{ext}", 2
        while candidate.lower() in used:
            candidate, n = f"{stem}_enhanced_{n}.{ext}", n + 1
        used.add(candidate.lower())
        result.append(candidate)
    return result


def enhance_batch(files, params: Params = Params(), fmt: str = "png", progress=None) -> list:
    """Enhance many images at full resolution.

    files: list of (file name, file bytes). One unreadable file does not
    stop the rest. Results are stored encoded to keep memory low.
    """
    names = [n for n, _ in files]
    items = []
    for i, ((name, data), out_name) in enumerate(zip(files, _output_names(names, fmt)), start=1):
        item = BatchItem(name=name, output_name=out_name)
        try:
            img = decode_image(data)
            if img is None:
                item.error = "Could not read this file as an image."
            else:
                result = enhance(img, params)
                item.before, item.after = image_metrics(img), image_metrics(result)
                item.data = encode_image(result, fmt)
        except Exception as exc:  # keep going with the other files
            item.error = f"Failed: {exc}"
        items.append(item)
        if progress:
            progress(i, len(files))
    return items


def make_zip(items) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as zf:
        for item in items:
            if item.data:
                zf.writestr(item.output_name, item.data)
    return buffer.getvalue()


def batch_metrics_df(items) -> pd.DataFrame:
    rows = []
    for it in items:
        row = {"file": it.name, "status": "error" if it.error else "ok",
               "output": it.output_name if not it.error else ""}
        for key in ("brightness", "contrast", "color_cast"):
            row[f"{key}_before"] = it.before[key] if it.before else None
            row[f"{key}_after"] = it.after[key] if it.after else None
        row["error"] = it.error or ""
        rows.append(row)
    return pd.DataFrame(rows)
