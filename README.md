# Aqua Image Enhancer

Improve underwater photos with classical image processing. Upload one image or a whole batch, tune the pipeline with live sliders, compare before and after, and export the results as a ZIP. No AI model and no training: just OpenCV and NumPy.

**Live demo:** _add your Streamlit Cloud link here_

![Before and after](assets/demo-before-after.png)

_Left half of each image is the original, right half is enhanced. These are synthetic demo images (see "Demo images" below)._

## Pipeline

```
Input image
   ↓
Color correction   red-channel compensation + gray world
   ↓
CLAHE              contrast, applied to the lightness channel only
   ↓
Gamma correction   brightness
   ↓
Enhanced image
```

| Step | What it fixes | Setting |
|---|---|---|
| Color correction | Water absorbs red light first, so photos turn blue or green. The red channel is restored from the green one, then the channel averages are balanced (gray-world assumption). | method, strength 0-1 |
| CLAHE | Haze and low contrast. Works on the L channel in LAB color space so colors are not shifted. | clip limit, tile size |
| Gamma | Dark images. Above 1 brightens, below 1 darkens. | gamma 0.5-2.5 |

Setting a step to its neutral value (strength 0, clip limit 0, gamma 1) switches it off.

## Features

- **Batch mode:** upload many images at once, enhance them all with the same settings, and download a ZIP plus a metrics CSV. One unreadable file does not stop the rest.
- **Live preview:** split slider (original on the left, enhanced on the right) or side by side.
- **Pipeline steps:** see the image after each stage.
- **Presets:** Balanced, Deep blue, Turbid green, Gentle. Moving any slider switches to Custom.
- **Histograms and metrics:** RGB histograms before and after, plus four numbers (below).
- **Full-resolution export:** previews are shrunk to 1000 px so sliders stay fast, but exports use the original size.
- **Command line:** process a folder without opening the browser.

## Metrics

| Metric | Meaning | Good result |
|---|---|---|
| Brightness | Mean lightness (L, 0-100) | depends on the photo |
| Contrast | Standard deviation of lightness | higher |
| Color cast | Distance of the average color from neutral gray (LAB a/b) | lower |
| Mean red | Average of the red channel | higher for underwater photos |

These numbers describe what changed. They do not prove that an image looks better, so always check the picture.

## Run locally

```powershell
git clone https://github.com/triwahyupra/aqua-image-enhancer.git
cd aqua-image-enhancer
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Without uploads the app shows the built-in demo images. Upload your own photos in the sidebar to use them.

## Command line

For large batches that are too big to upload in the browser:

```powershell
python cli.py photos\ enhanced\ --preset deep-blue --format jpg --csv metrics.csv
```

Presets: `balanced`, `deep-blue`, `turbid-green`, `gentle`. Override any value with `--wb`, `--wb-strength`, `--clip`, `--tile` or `--gamma`. The exit code is 1 if any file failed.

## Demo images

`sample_images/` holds six **synthetic** reef scenes. A colorful reef is drawn with a depth map, then degraded with a light-attenuation model (`I = J·t + B·(1−t)`, `t = exp(−β·depth)`), where red fades fastest and a blue or green veil is added. Regenerate them with `python scripts/make_demo_images.py`.

They are simulations, not photographs, so results on them show that the pipeline works but say little about real footage. For a real test, use your own raw underwater photos.

## Project structure

```
├── app.py            # Streamlit interface
├── enhancer.py       # Pipeline, metrics, batch processing
├── cli.py            # Command-line interface
├── scripts/          # Demo image generator
├── sample_images/    # Synthetic demo images
├── tests/            # 29 unit tests
└── assets/           # Screenshots
```

Run the tests:

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest tests
```

## Limitations

- Gray-world assumes the average color of the scene is neutral. In a photo that is mostly open water, it also turns the water gray, so lower the strength or use the Gentle preset.
- CLAHE also amplifies noise, especially at high clip limits.
- Settings are global. They are not adapted to depth, distance or lighting inside the frame.
- Photos that are already color corrected (for example, taken with a red filter) can end up over-enhanced.
- There is no ground truth for real photos, so the metrics are indicators, not a quality score.

## References

- C. O. Ancuti, C. Ancuti, C. De Vleeschouwer, P. Bekaert, "Color Balance and Fusion for Underwater Image Enhancement," IEEE Transactions on Image Processing, 2018. The red-channel compensation step is based on this paper.
- K. Zuiderveld, "Contrast Limited Adaptive Histogram Equalization," Graphics Gems IV, 1994.

## Tech

Python, OpenCV, NumPy, pandas, Streamlit, pytest

## Next steps

- Underwater dark-channel-prior dehazing
- Fusion-based enhancement (multiple versions blended by weight maps)
- Per-image automatic parameter selection
- Side-by-side comparison of two presets
- Evaluate on a public underwater dataset with reference images (for example UIEB)

## License

MIT
