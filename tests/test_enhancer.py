import sys
import zipfile
from dataclasses import replace
from io import BytesIO
from pathlib import Path

import cv2
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import cli  # noqa: E402
from enhancer import (  # noqa: E402
    PRESETS,
    WB_GRAY_WORLD,
    WB_NONE,
    WB_UNDERWATER,
    Params,
    adjust_gamma,
    apply_clahe,
    batch_metrics_df,
    channel_histograms,
    compensate_red,
    decode_image,
    encode_image,
    enhance,
    enhance_batch,
    enhance_steps,
    gray_world,
    image_metrics,
    make_zip,
    resize_max,
    split_view,
    white_balance,
)

DEMO = ROOT / "sample_images"


def blue_cast_image(h=60, w=80, seed=0):
    """A scene with its red channel mostly gone, like water at depth."""
    rng = np.random.default_rng(seed)
    base = rng.integers(60, 200, (h, w, 1)).astype(np.float32)
    img = np.concatenate([base * 1.0, base * 0.7, base * 0.15], axis=2)  # B, G, R
    return np.clip(img, 0, 255).astype(np.uint8)


# ---- individual steps ------------------------------------------------------
def test_gray_world_equalises_channel_means():
    rng = np.random.default_rng(2)
    base = rng.integers(60, 200, (60, 80, 1)).astype(np.float32)
    mild = np.concatenate([base, base * 0.8, base * 0.5], axis=2).astype(np.uint8)  # within the gain cap
    means = gray_world(mild).reshape(-1, 3).mean(axis=0)
    assert means.max() - means.min() < 6


def test_gray_world_gain_is_capped():
    img = np.zeros((20, 20, 3), np.uint8)
    img[..., 0] = 200
    img[..., 1] = 200
    img[..., 2] = 1  # almost no red
    assert gray_world(img, max_gain=3.0)[..., 2].max() <= 3 + 1


def test_red_compensation_raises_red_only():
    img = blue_cast_image()
    out = compensate_red(img)
    assert out[..., 2].mean() > img[..., 2].mean() * 2
    assert np.array_equal(out[..., :2], img[..., :2])


def test_red_compensation_leaves_red_heavy_image_alone():
    img = np.full((10, 10, 3), (40, 80, 200), np.uint8)  # red already strongest
    assert np.array_equal(compensate_red(img), img)


def test_white_balance_strength_blends():
    img = blue_cast_image()
    none = white_balance(img, WB_UNDERWATER, 0.0)
    half = white_balance(img, WB_UNDERWATER, 0.5)
    full = white_balance(img, WB_UNDERWATER, 1.0)
    assert np.array_equal(none, img)
    assert image_metrics(img)["red_mean"] < image_metrics(half)["red_mean"] < image_metrics(full)["red_mean"]


def test_white_balance_unknown_method():
    with pytest.raises(ValueError):
        white_balance(blue_cast_image(), "magic", 1.0)


def test_clahe_raises_contrast_and_zero_clip_is_identity():
    rng = np.random.default_rng(1)
    flat = rng.integers(100, 130, (80, 80, 3)).astype(np.uint8)
    assert image_metrics(apply_clahe(flat, 3.0))["contrast"] > image_metrics(flat)["contrast"]
    assert np.array_equal(apply_clahe(flat, 0), flat)


def test_gamma_direction_and_identity():
    img = np.full((10, 10, 3), 100, np.uint8)
    assert adjust_gamma(img, 1.5).mean() > 100
    assert adjust_gamma(img, 0.7).mean() < 100
    assert np.array_equal(adjust_gamma(img, 1.0), img)
    with pytest.raises(ValueError):
        adjust_gamma(img, 0)


# ---- pipeline --------------------------------------------------------------
def test_neutral_params_leave_image_unchanged():
    img = blue_cast_image()
    neutral = Params(WB_NONE, 0.0, 0.0, 8, 1.0)
    assert np.array_equal(enhance(img, neutral), img)


def test_enhance_keeps_shape_and_dtype():
    img = blue_cast_image()
    out = enhance(img, Params())
    assert out.shape == img.shape and out.dtype == np.uint8


def test_steps_are_in_pipeline_order():
    steps = enhance_steps(blue_cast_image(), Params())
    assert list(steps) == ["Original", "1. Color correction", "2. CLAHE", "3. Gamma (final)"]


def test_enhance_does_not_modify_input():
    img = blue_cast_image()
    copy = img.copy()
    enhance(img, Params())
    assert np.array_equal(img, copy)


@pytest.mark.parametrize("name", list(PRESETS))
def test_every_preset_improves_demo_images(name):
    for path in sorted(DEMO.glob("*.jpg")):
        img = cv2.imread(str(path))
        before, after = image_metrics(img), image_metrics(enhance(img, PRESETS[name]))
        assert after["color_cast"] < before["color_cast"], path.name
        assert after["red_mean"] > before["red_mean"], path.name


# ---- helpers ---------------------------------------------------------------
def test_resize_max():
    img = np.zeros((400, 800, 3), np.uint8)
    assert resize_max(img, 200).shape[:2] == (100, 200)
    assert resize_max(img, 1000) is img


def test_encode_decode_roundtrip():
    img = blue_cast_image()
    assert np.array_equal(decode_image(encode_image(img, "png")), img)
    assert decode_image(encode_image(img, "jpg")).shape == img.shape


def test_decode_rejects_garbage():
    assert decode_image(b"") is None
    assert decode_image(b"definitely not an image") is None


def test_split_view_halves():
    before = np.full((50, 100, 3), 10, np.uint8)
    after = np.full((50, 100, 3), 200, np.uint8)
    out = split_view(before, after, 0.5)
    assert out.shape == before.shape
    assert np.array_equal(out[40:, :40], before[40:, :40])
    assert np.array_equal(out[40:, 60:], after[40:, 60:])
    with pytest.raises(ValueError):
        split_view(before, after[:, :50])


def test_split_view_extremes_do_not_crash():
    a, b = blue_cast_image(), blue_cast_image(seed=1)
    for pos in (0.0, 1.0, 1.5, -1):
        assert split_view(a, b, pos).shape == a.shape


def test_metrics_on_known_images():
    gray = np.full((20, 20, 3), 128, np.uint8)
    m = image_metrics(gray)
    assert m["color_cast"] < 1 and m["contrast"] == 0
    assert image_metrics(blue_cast_image())["color_cast"] > 10


def test_histograms_sum_to_100():
    h = channel_histograms(blue_cast_image())
    assert list(h.columns) == ["Red", "Green", "Blue"]
    assert h.sum().round(3).tolist() == [100.0, 100.0, 100.0]


# ---- batch -----------------------------------------------------------------
def test_batch_handles_bad_files_and_duplicate_names():
    good = encode_image(blue_cast_image(), "png")
    files = [("a.png", good), ("a.png", good), ("broken.png", b"nope"), ("b.jpg", good)]
    items = enhance_batch(files, Params(), "png")
    assert [i.error is None for i in items] == [True, True, False, True]
    outputs = [i.output_name for i in items]
    assert len(set(outputs)) == len(outputs)
    assert outputs[0] == "a_enhanced.png" and outputs[1] == "a_enhanced_2.png"
    with zipfile.ZipFile(BytesIO(make_zip(items))) as zf:
        assert sorted(zf.namelist()) == ["a_enhanced.png", "a_enhanced_2.png", "b_enhanced.png"]


def test_batch_progress_and_metrics_table():
    good = encode_image(blue_cast_image(), "png")
    calls = []
    items = enhance_batch([("x.png", good), ("y.png", good)], Params(), "jpg",
                          progress=lambda i, n: calls.append((i, n)))
    assert calls == [(1, 2), (2, 2)]
    df = batch_metrics_df(items)
    assert list(df["status"]) == ["ok", "ok"]
    assert (df["color_cast_after"] < df["color_cast_before"]).all()
    assert items[0].output_name.endswith(".jpg")


def test_batch_exports_full_resolution():
    big = np.tile(blue_cast_image(), (20, 20, 1))  # 1200 x 1600
    item = enhance_batch([("big.png", encode_image(big, "png"))], Params())[0]
    assert decode_image(item.data).shape == big.shape


# ---- command line ----------------------------------------------------------
def test_cli_folder(tmp_path):
    src, out = tmp_path / "in", tmp_path / "out"
    src.mkdir()
    for i in range(3):
        (src / f"p{i}.png").write_bytes(encode_image(blue_cast_image(seed=i), "png"))
    (src / "notes.txt").write_text("ignored")
    csv = tmp_path / "m.csv"
    code = cli.main([str(src), str(out), "--preset", "deep-blue", "--gamma", "1.3",
                     "--format", "jpg", "--csv", str(csv)])
    assert code == 0
    assert sorted(p.name for p in out.iterdir()) == ["p0_enhanced.jpg", "p1_enhanced.jpg", "p2_enhanced.jpg"]
    assert csv.read_text().startswith("file,status")


def test_cli_reports_failures_and_missing_input(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    (src / "ok.png").write_bytes(encode_image(blue_cast_image(), "png"))
    (src / "bad.png").write_bytes(b"corrupt")
    assert cli.main([str(src), str(tmp_path / "out")]) == 1
    assert (tmp_path / "out" / "ok_enhanced.png").exists()
    assert cli.main([str(tmp_path / "missing"), str(tmp_path / "o")]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert cli.main([str(empty), str(tmp_path / "o")]) == 2


def test_cli_overrides_replace_preset_values():
    assert replace(PRESETS["Balanced"], gamma=1.5).gamma == 1.5
