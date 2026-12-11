"""Generate synthetic underwater demo images.

    python scripts/make_demo_images.py

A colorful reef scene is drawn together with a depth map, then degraded with a
simple light-attenuation model:  I = J * t + B * (1 - t),  t = exp(-beta * depth)
Red light is absorbed fastest, so images turn blue or green and lose contrast.
These are simulations, not real photographs.
"""
from pathlib import Path

import cv2
import numpy as np

W, H = 640, 420
OUT = Path(__file__).resolve().parent.parent / "sample_images"

# BGR colors of the "true" reef
CORAL_COLORS = [(40, 120, 240), (160, 60, 220), (40, 220, 240), (180, 80, 120), (90, 200, 110)]
FAR = 8.0  # depth of open water


def textured_blob(img, depth, center, axes, color, d, rng):
    mask = np.zeros((H, W), np.uint8)
    cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
    noise = cv2.GaussianBlur(rng.normal(0, 1, (H, W)).astype(np.float32), (0, 0), 2.5)
    shade = np.clip(1 + 0.35 * noise / (noise.std() + 1e-6), 0.6, 1.4)
    layer = np.clip(np.array(color, np.float32) * shade[..., None], 0, 255)
    img[mask > 0] = layer[mask > 0]
    depth[mask > 0] = d


def branching(img, depth, base, color, d, rng, length=70, level=0):
    if level > 3:
        return
    angle = rng.uniform(-0.6, 0.6) + (np.pi / 2)
    end = (int(base[0] + length * np.cos(angle) * rng.uniform(0.8, 1.2)),
           int(base[1] - length * np.sin(angle)))
    thick = max(2, 7 - level * 2)
    cv2.line(img, base, end, color, thick)
    cv2.line(depth, base, end, d, thick)
    for _ in range(2):
        branching(img, depth, end, color, d, rng, length * 0.7, level + 1)


def fish(img, depth, cx, cy, a, b, color, d):
    tw, th = int(a * 0.6), b + 3
    cv2.ellipse(img, (cx, cy), (a, b), 0, 0, 360, color, -1)
    tail = np.array([(cx - a, cy), (cx - a - tw, cy - th), (cx - a - tw, cy + th)], np.int32)
    cv2.fillPoly(img, [tail], color)
    cv2.circle(img, (cx + a // 2, cy - b // 3), 2, (30, 30, 30), -1)
    cv2.ellipse(depth, (cx, cy), (a, b), 0, 0, 360, d, -1)
    cv2.fillPoly(depth, [tail], d)


def build_scene(seed):
    """Return the true-color scene J and its depth map."""
    rng = np.random.default_rng(seed)
    img = np.full((H, W, 3), (200, 150, 60), np.uint8)  # placeholder water
    depth = np.full((H, W), FAR, np.float32)

    # seabed with a wavy horizon, nearer at the bottom of the frame
    horizon = int(H * 0.62)
    pts = [(x, int(horizon + 8 * np.sin(x / 40 + seed))) for x in range(0, W + 1, 10)]
    seabed = np.zeros((H, W), np.uint8)
    cv2.fillPoly(seabed, [np.array(pts + [(W, H), (0, H)], np.int32)], 255)
    img[seabed > 0] = (135, 175, 205)
    rows = np.linspace(4.5, 1.0, H, dtype=np.float32)[:, None]
    depth[seabed > 0] = np.broadcast_to(rows, (H, W))[seabed > 0]

    # far to near: background corals, branching corals, domes, then fish
    for _ in range(4):
        cx, cy = int(rng.integers(40, W - 40)), int(rng.integers(horizon - 10, horizon + 30))
        textured_blob(img, depth, (cx, cy), (int(rng.integers(30, 55)), int(rng.integers(20, 35))),
                      CORAL_COLORS[int(rng.integers(0, 5))], 3.8, rng)
    for _ in range(3):
        base = (int(rng.integers(60, W - 60)), int(rng.integers(horizon + 20, H - 40)))
        branching(img, depth, base, CORAL_COLORS[int(rng.integers(0, 5))], 2.6, rng)
    for _ in range(3):
        cx, cy = int(rng.integers(70, W - 70)), int(rng.integers(H - 110, H - 30))
        textured_blob(img, depth, (cx, cy), (int(rng.integers(45, 80)), int(rng.integers(28, 48))),
                      CORAL_COLORS[int(rng.integers(0, 5))], 1.4, rng)
    for _ in range(5):
        fish(img, depth, int(rng.integers(90, W - 60)), int(rng.integers(60, horizon - 20)),
             int(rng.integers(16, 28)), int(rng.integers(7, 12)),
             [(40, 140, 250), (40, 210, 250), (60, 90, 240)][int(rng.integers(0, 3))],
             float(rng.uniform(2.2, 4.0)))
    return img, depth


def degrade(scene, depth, beta, veil, rng):
    t = np.exp(-depth[..., None] * np.array(beta, np.float32))
    out = scene.astype(np.float32) * t + np.array(veil, np.float32) * (1 - t)
    out = cv2.GaussianBlur(out, (0, 0), 0.9)
    out += rng.normal(0, 3, out.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


# BGR attenuation per channel and veil (backscatter) color
VARIANTS = {
    "blue":  ((0.08, 0.25, 0.90), (170, 120, 40)),
    "green": ((0.30, 0.12, 0.80), (110, 170, 60)),
    "deep":  ((0.06, 0.35, 1.20), (120, 70, 20)),
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(3)
    for scene_id, seed in enumerate((11, 29), start=1):
        scene, depth = build_scene(seed)
        for name, (beta, veil) in VARIANTS.items():
            img = degrade(scene, depth, beta, veil, rng)
            path = OUT / f"reef_{name}_{scene_id}.jpg"
            cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
            print("wrote", path.name)


if __name__ == "__main__":
    main()
