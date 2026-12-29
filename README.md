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

Click **Start drawing** to run the first pass (100 stages of 20 generations) and the masked detail pass (40 stages of 30 generations). The live preview shows progress through each pass. The generation counter restarts at each stage and can skip numbers when drawing is fast. Save all 141 frames, including the blank canvas, or just `out/final.png`.

### Jupyter

```sh
uv run jupyter notebook GeneticDrawing.ipynb
```

Run the notebook cells in order. The last cell saves the generated images to `out/`.
