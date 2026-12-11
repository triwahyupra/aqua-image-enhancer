from pathlib import Path

import cv2
import pandas as pd
import streamlit as st

from enhancer import (
    METRIC_LABELS,
    PRESETS,
    WB_LABELS,
    WB_METHODS,
    Params,
    batch_metrics_df,
    channel_histograms,
    decode_image,
    enhance,
    enhance_batch,
    enhance_steps,
    image_metrics,
    make_zip,
    resize_max,
    split_view,
)

DEMO_DIR = Path(__file__).parent / "sample_images"
PREVIEW_MAX = 1000  # previews are shrunk so the sliders stay fast
IMAGE_TYPES = ["jpg", "jpeg", "png", "bmp", "webp"]
CHANNEL_COLORS = ["#e74c3c", "#2ecc71", "#3498db"]

st.set_page_config(page_title="Aqua Image Enhancer", layout="wide")
st.title("Aqua Image Enhancer")
st.write(
    "Improve underwater photos with classical image processing: "
    "**color correction → CLAHE → gamma**. No AI model, just OpenCV and NumPy."
)


def rgb(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


@st.cache_data(show_spinner=False)
def load_preview(data: bytes):
    img = decode_image(data)
    return None if img is None else resize_max(img, PREVIEW_MAX)


# ---- settings (kept in session state so presets can move the sliders) -------
def _set_params(p: Params):
    st.session_state.update(
        wb_method=p.wb_method, wb_strength=p.wb_strength,
        clip_limit=p.clip_limit, tile_size=p.tile_size, gamma=p.gamma,
    )


def apply_preset():
    name = st.session_state["preset"]
    if name in PRESETS:
        _set_params(PRESETS[name])


def mark_custom():
    st.session_state["preset"] = "Custom"


if "preset" not in st.session_state:
    st.session_state["preset"] = "Balanced"
    _set_params(PRESETS["Balanced"])

with st.sidebar:
    st.header("Images")
    uploaded = st.file_uploader(
        "Upload one or many images", type=IMAGE_TYPES, accept_multiple_files=True)

    st.header("Enhancement")
    st.selectbox("Preset", list(PRESETS) + ["Custom"], key="preset", on_change=apply_preset)
    st.selectbox("Color correction", WB_METHODS, key="wb_method",
                 format_func=WB_LABELS.get, on_change=mark_custom)
    st.slider("Color correction strength", 0.0, 1.0, step=0.05,
              key="wb_strength", on_change=mark_custom)
    st.slider("CLAHE clip limit (0 = off)", 0.0, 6.0, step=0.5,
              key="clip_limit", on_change=mark_custom)
    st.slider("CLAHE tile size", 2, 16, key="tile_size", on_change=mark_custom)
    st.slider("Gamma (above 1 brightens)", 0.5, 2.5, step=0.05,
              key="gamma", on_change=mark_custom)

params = Params(
    wb_method=st.session_state["wb_method"],
    wb_strength=float(st.session_state["wb_strength"]),
    clip_limit=float(st.session_state["clip_limit"]),
    tile_size=int(st.session_state["tile_size"]),
    gamma=float(st.session_state["gamma"]),
)

# ---- which images to work on -------------------------------------------------
if uploaded:
    files = [(f.name, f.getvalue()) for f in uploaded]
else:
    files = [(p.name, p.read_bytes()) for p in sorted(DEMO_DIR.glob("*.jpg"))]
    if files:
        st.info("Showing the built-in demo images (synthetic). "
                "Upload your own photos in the sidebar to enhance them.")
if not files:
    st.warning("Upload at least one image to begin.")
    st.stop()

names = [name for name, _ in files]
index = 0
if len(files) > 1:
    index = st.selectbox("Image to preview", range(len(files)),
                         format_func=lambda i: f"{i + 1}. {names[i]}")

before = load_preview(files[index][1])
if before is None:
    st.error(f"{names[index]} could not be read as an image.")
    st.stop()
after = enhance(before, params)

# ---- preview ----------------------------------------------------------------
tab_compare, tab_steps, tab_analysis = st.tabs(["Compare", "Pipeline steps", "Histograms and metrics"])

with tab_compare:
    mode = st.radio("View", ["Split slider", "Side by side"], horizontal=True)
    if mode == "Split slider":
        pos = st.slider("Split position (left = original, right = enhanced)", 0, 100, 50)
        st.image(rgb(split_view(before, after, pos / 100)), width="stretch")
    else:
        c1, c2 = st.columns(2)
        c1.image(rgb(before), caption="Original", width="stretch")
        c2.image(rgb(after), caption="Enhanced", width="stretch")
    st.caption(f"Preview is limited to {PREVIEW_MAX}px for speed. "
               "Exports below use the full resolution.")

with tab_steps:
    steps = enhance_steps(before, params)
    cols = st.columns(len(steps))
    for col, (title, img) in zip(cols, steps.items()):
        col.image(rgb(img), caption=title, width="stretch")
    st.caption("A step that is switched off (strength 0, clip limit 0, gamma 1) leaves the image unchanged.")

with tab_analysis:
    m_before, m_after = image_metrics(before), image_metrics(after)
    table = pd.DataFrame({"Original": m_before, "Enhanced": m_after})
    table["Change"] = (table["Enhanced"] - table["Original"]).round(1)
    st.dataframe(table.rename(index=METRIC_LABELS), width="stretch")
    st.caption("A good result usually shows a lower color cast, a higher red mean and a higher contrast.")
    h1, h2 = st.columns(2)
    h1.markdown("**Original**")
    h1.line_chart(channel_histograms(before), color=CHANNEL_COLORS, height=220)
    h2.markdown("**Enhanced**")
    h2.line_chart(channel_histograms(after), color=CHANNEL_COLORS, height=220)

# ---- batch export -----------------------------------------------------------
st.divider()
st.subheader("Enhance and export")
fmt = st.radio("Output format", ["PNG", "JPEG"], horizontal=True)
st.caption(f"{len(files)} image(s) will be enhanced at full resolution with the settings in the sidebar.")

signature = (tuple((n, len(d)) for n, d in files), params, fmt)
if st.button("Enhance all images", type="primary"):
    bar = st.progress(0.0, text="Starting...")
    items = enhance_batch(
        files, params, fmt.lower(),
        progress=lambda i, n: bar.progress(i / n, text=f"Enhancing {i} of {n}"),
    )
    bar.empty()
    st.session_state["batch"] = {"signature": signature, "items": items, "zip": make_zip(items)}

batch = st.session_state.get("batch")
if batch:
    if batch["signature"] != signature:
        st.info("The images or settings changed since the last run. Run it again to update the results.")
    else:
        items = batch["items"]
        ok = [i for i in items if not i.error]
        (st.success if len(ok) == len(items) else st.warning)(
            f"Enhanced {len(ok)} of {len(items)} images.")
        for item in items:
            if item.error:
                st.error(f"{item.name}: {item.error}")

        df = batch_metrics_df(items)
        st.dataframe(df.drop(columns=["error"]), hide_index=True, width="stretch")

        d1, d2, d3 = st.columns(3)
        if len(ok) == 1:
            d1.download_button(f"Download {ok[0].output_name}", ok[0].data, ok[0].output_name,
                               f"image/{'png' if fmt == 'PNG' else 'jpeg'}")
        elif ok:
            d1.download_button("Download all as ZIP", batch["zip"],
                               "enhanced_images.zip", "application/zip")
        d2.download_button("Download metrics (CSV)", df.to_csv(index=False).encode("utf-8"),
                           "enhancement_metrics.csv", "text/csv")
