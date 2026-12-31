# Genetic Drawing
This is a toy project I did around 2017 for imitating a drawing process given a target image (inspired by many examples of genetic drawing on the internet, and this was my take on it, mostly as an exercise). 

Due to a popular request, it is now opensource 🙂

Examples of generated images:

![](imgs/img1.gif) <img src="imgs/img2.gif" width="380">

It also supports user-created sampling masks, in case you'd like to specify regions where more brushstrokes are needed (for ex, to allocate more finer details)


<img src="imgs/img3.gif">


## Run the notebooks

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then run `uv sync --locked` from the project root. uv uses Python 3.13 by default and installs the locked dependencies in `.venv`.

### marimo

The marimo notebook uses `genetic_drawing_v2.py`. Add brush images to `brushes/watercolor/` before starting a drawing. V2 loads them once per drawing as grayscale masks. White applies the stroke's full paint shade, black leaves the canvas unchanged, and gray blends the two.

```sh
uv run marimo run GeneticDrawing.py
```

Choose **Grace Hopper** (the Matplotlib sample portrait) or **Beach**, then click **Start drawing**. Separate cells run V2, adaptive V2 and the original Jupyter engine. Uncheck **Also paint with the original Python algorithm (slower)** for a quicker two-way comparison. Each painting goes through the first pass (100 stages of 20 generations) and the detail pass (40 stages of 30 generations). The live preview targets 15 fps on one canvas per painting. It keeps the current frame visible while decoding the next one and skips stale previews when busy. The generation counter restarts at each stage and can skip numbers when drawing is fast. Compare the final paintings side by side, then choose a painting to save. Save all 141 frames, including the blank canvas, or just `final.png` in the selected engine’s folder (`original/`, `v2/` or `adaptive/`) under `out/grace_hopper/` for the portrait or `out/` for the beach.

### Adaptive brushwork

V2 and adaptive use seed 0. The original uses time-based randomness. The beach defaults to `mask.jpg` for the original and V2 detail passes. Uncheck the mask to compare edge sampling alone with adaptive guidance. The portrait always uses automatic guidance. After a run, expand **Inspect attention maps** to see each cue, the combined source map and the priority used to start the last stage.

- Lower **Center bias** for off-center subjects. At zero, location has no influence.
- Raise **Error weight** to move strokes away from areas that already match the painting goal. At zero, priority stays fixed throughout the drawing.

The source analysis uses three Gaussian scales (1, 2.5 and 6 pixels on an image capped at 512 pixels along its longest side). It combines Sobel magnitude, Difference of Gaussians, sliding-window standard deviation, chroma contrast modulated by saturation, and center-surround luminance contrast. Fine texture loses weight when it disappears with smoothing. Color guides placement even though the painting stays grayscale.

Each stage compares the blurred canvas to a target softened outside the focus areas. The difference can reduce a region’s priority, never raise it above its source importance. Sampling shifts from broad coverage toward the squared priority map with a small uniform allowance. At full focus, stroke scales range from 1.2× the scheduled size in quiet areas to 0.4× at peak priority. High priority also narrows angular variation and favors small local adjustments. Strong background shapes can still draw attention, especially near the center.

For Python experiments, pass settings explicitly. All weights accept values from 0 to 1. Set individual cues to zero to disable them. Omitting settings or setting `focus=0` restores edge sampling. A custom sampling mask overrides adaptive guidance until cleared with `set_sampling_mask(None)`.

```python
from attention import AttentionSettings
from genetic_drawing_v2 import GeneticDrawingV2

settings = AttentionSettings(center_bias=0.55, error=0.45, color=0.16)
drawing = GeneticDrawingV2("example.jpg", seed=0, attention=settings)
drawing.generate(100, 20)
drawing.set_brush_range([[0.05, 0.1], [0.1, 0.2]])
painting = drawing.generate(40, 30)
```

### Jupyter

```sh
uv run jupyter notebook GeneticDrawing.ipynb
```

Run the notebook cells in order. The last cell saves the generated images to `out/`.
