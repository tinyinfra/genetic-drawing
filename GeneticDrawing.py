import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import time
    from pathlib import Path

    import cv2
    import marimo as mo
    from attention import AttentionSettings
    from genetic_drawing_v2 import GeneticDrawingV2

    return AttentionSettings, GeneticDrawingV2, Path, cv2, mo, time


@app.cell(hide_code=True)
def _(mo):
    def centered_image(image, caption=None):
        return mo.image(image, caption=caption, width="100%").style(
            {"width": "100%", "max-width": "600px", "margin": "0 auto"}
        )

    return (centered_image,)


@app.cell(hide_code=True)
def _(mo):
    subject = mo.ui.dropdown(["Grace Hopper", "Beach"], value="Grace Hopper", label="Subject")
    mo.vstack([mo.md("# Genetic drawing"), subject])
    return (subject,)


@app.cell(hide_code=True)
def _(Path, centered_image, mo, subject):
    from matplotlib import get_data_path as _get_data_path

    beach = subject.value == "Beach"
    photo = "example.jpg" if beach else str(Path(_get_data_path()) / "sample_data/grace_hopper.jpg")
    use_mask = mo.ui.checkbox(value=beach, label="Use mask.jpg for original and V2 detail")
    include_original = mo.ui.checkbox(value=True, label="Also paint with the original Python algorithm (slower)")
    bias = mo.ui.slider(0, 1, step=0.05, value=0.55, label="Center bias", show_value=True)
    residual = mo.ui.slider(0, 1, step=0.05, value=0.45, label="Error weight", show_value=True)
    draw = mo.ui.run_button(label="Start drawing", kind="success")
    mo.vstack([
        mo.md("""
        Each engine paints 1,400 strokes. The original uses time-based randomness
        and can take several minutes. V2 and adaptive use seed 0. The sliders
        affect only the adaptive painting.

        Scroll down for the algorithm walkthrough, expandable Python source
        and performance breakdown. You can read them before drawing.
        """),
        centered_image(photo, caption=subject.value),
        include_original,
        use_mask if beach else mo.md("The portrait uses automatic guidance for all three versions."),
        mo.hstack([bias, residual], justify="start"),
        draw,
    ])
    return beach, bias, draw, include_original, photo, residual, use_mask


@app.cell
def _(mo, time):
    from drawing_preview import DrawingPreview as _DrawingPreview

    def paint(label, gen, *, mask=False):
        started = time.monotonic()

        last_slot = -1
        preview = _DrawingPreview()
        mo.output.replace(mo.ui.anywidget(preview))

        def _run_pass(pass_name, stages, generations):
            def update(stage, generation, image):
                nonlocal last_slot
                # Sample at 15 fps without accumulating timing drift.
                slot = int((time.monotonic() - started) * 15)
                if slot == last_slot:
                    return
                last_slot = slot
                completed = (stage - 1) * generations + generation
                percent = 100 * completed / (stages * generations)

                preview.show_frame(
                    image,
                    f"{label} · {pass_name} · {percent:.1f}% · "
                    f"Stage {stage} of {stages} · Generation {generation} of {generations}",
                )

            return gen.generate(stages, generations, on_progress=update)

        base = _run_pass("First pass", 100, 20)
        if mask:
            gen.set_sampling_mask("mask.jpg")
        gen.set_brush_range([[0.05, 0.1], [0.1, 0.2]])
        final = _run_pass("Detail pass", 40, 30)
        mo.output.replace(mo.vstack([
            mo.md(f"### {label} · {time.monotonic() - started:.1f} s including previews"),
            mo.hstack([
                mo.image(base, caption="First pass", width="100%"),
                mo.image(final, caption="Detail pass", width="100%"),
            ], widths="equal"),
        ]))
        return gen

    return (paint,)


@app.cell(hide_code=True)
def _(GeneticDrawingV2, draw, mo, paint, photo, use_mask):
    mo.stop(not draw.value)
    v2_label = "V2 · edges + mask" if use_mask.value else "V2 · edges"
    v2 = paint(v2_label, GeneticDrawingV2(photo, seed=0), mask=use_mask.value)
    return v2, v2_label


@app.cell(hide_code=True)
def _(AttentionSettings, GeneticDrawingV2, bias, draw, mo, paint, photo, residual):
    mo.stop(not draw.value)
    _settings = AttentionSettings(center_bias=bias.value, error=residual.value)
    adaptive = paint("Adaptive", GeneticDrawingV2(photo, seed=0, attention=_settings))
    return (adaptive,)


@app.cell(hide_code=True)
def _(draw, include_original, mo, paint, photo, time, use_mask):
    mo.stop(not draw.value)
    original = None
    if include_original.value:
        from genetic_drawing import GeneticDrawing as _Original

        original = paint("Original", _Original(photo, seed=time.time()), mask=use_mask.value)
    return (original,)


@app.cell(hide_code=True)
def _(adaptive, mo, original, v2, v2_label):
    paintings = {}
    if original is not None:
        paintings["Original"] = original.imgBuffer
    paintings["V2"] = v2.frames
    paintings["Adaptive"] = adaptive.frames
    mo.vstack([
        mo.md("## Final paintings"),
        mo.hstack([
            mo.image(frames[-1], caption=v2_label if name == "V2" else name, width="100%")
            for name, frames in paintings.items()
        ], widths="equal"),
    ])
    return (paintings,)


@app.cell(hide_code=True)
def _(adaptive, beach, centered_image, cv2, mo):
    _cues = adaptive.attention.cues
    _maps = [
        ("Sobel edges", _cues["edge"], "Sharp changes in brightness", "Outlines of the figures and the horizon"),
        ("Difference of Gaussians", _cues["dog"], "Details that fade with more blur", "Narrow bands of foam"),
        ("Local contrast", _cues["contrast"], "A mix of light and dark tones nearby", "Dark figures against bright water"),
        ("Color contrast", _cues["color"], "Distinctive colors, boosted by saturation", "Almost entirely dark in this grayscale photo"),
        ("Center-surround saliency", _cues["saliency"], "Shapes that stand out from a wider area", "The group of people against the surf"),
        ("Source importance", adaptive.attention.importance, "Combined visual cues after texture suppression and center bias", "Which shapes the painter aims to preserve"),
        ("Last stage priority", adaptive.importance, "Important areas still needing refinement", "Compare with source importance. Dimmer areas were already a closer match"),
    ]
    if not beach:
        _examples = [
            "The cap brim and shoulder outline",
            "Thin folds and highlights on the cap",
            "White collar against the dark jacket",
            "The flag and shifts in skin tone",
            "Bright insignia against dark fabric",
            "Compare the face with the collar and stars",
            "Look for areas that dimmed as the canvas improved",
        ]
        _maps = [(name, values, signal, example)
                 for (name, values, signal, _), example in zip(_maps, _examples, strict=True)]
    _guide = mo.md(
        "Dark purple means a weak response. Bright yellow means a strong one. "
        "The first five maps measure the photo. The last two guide the brush.\n\n"
        "| Map | What lights up | What to look for |\n"
        "|---|---|---|\n"
        + "\n".join(f"| {name} | {signal} | {example} |" for name, _, signal, example in _maps)
    )
    _images = [
        centered_image(
            cv2.cvtColor(cv2.applyColorMap((values * 255).astype("uint8"), cv2.COLORMAP_INFERNO),
                         cv2.COLOR_BGR2RGB),
            caption=name,
        )
        for name, values, _, _ in _maps
    ]
    mo.accordion({"Inspect attention maps": mo.vstack([_guide, *_images])})
    return


@app.cell(hide_code=True)
def _(mo, paintings):
    save_version = mo.ui.dropdown(
        list(paintings), value="Adaptive", label="Painting to save"
    )
    save_all = mo.ui.run_button(label=f"Save all {len(paintings['Adaptive'])} frames")
    save_final = mo.ui.run_button(label="Save final image only")
    mo.vstack([
        mo.md("Each painting has its own folder in `out/`. Existing files with the same names will be replaced."),
        mo.hstack([save_version, save_all, save_final], justify="start"),
    ])
    return save_all, save_final, save_version


@app.cell(hide_code=True)
def _(Path, beach, cv2, mo, paintings, save_all, save_final, save_version):
    mo.stop(not (save_all.value or save_final.value))
    _frames = paintings[save_version.value]
    _root = Path("out") if beach else Path("out/grace_hopper")
    _folder = _root / save_version.value.lower()
    _folder.mkdir(parents=True, exist_ok=True)
    _files = (
        [(f"{i:06d}.png", frame) for i, frame in enumerate(_frames)]
        if save_all.value else [("final.png", _frames[-1])]
    )
    for _name, _image in _files:
        if not cv2.imwrite(str(_folder / _name), _image):
            raise OSError(f"Could not save {_name}")
    mo.md(f"Saved {len(_files)} image(s) to `{_folder}/`.")
    return


@app.cell(hide_code=True)
def _(Path, mo):
    import ast
    import textwrap

    # Read definitions without importing the legacy Jupyter dependencies.
    def source_notes(filename, *names):
        path = Path(filename)
        if not path.exists():
            return mo.md(f"Source unavailable in this checkout — `{filename}`")
        source = path.read_text(encoding="utf-8")
        lines = source.splitlines()
        definitions = {}
        for node in ast.parse(source).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                definitions[node.name] = node
                if isinstance(node, ast.ClassDef):
                    for method in node.body:
                        if isinstance(method, ast.FunctionDef):
                            definitions[f"{node.name}.{method.name}"] = method
        panels = {}
        for name in names:
            node = definitions.get(name)
            if node is None:
                panels[name] = mo.md(f"Definition missing from `{filename}`.")
                continue
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            code = textwrap.dedent("\n".join(lines[first - 1:node.end_lineno]))
            panels[f"{filename} · {name} · lines {first}–{node.end_lineno}"] = mo.md(
                f"```python\n{code}\n```"
            )
        return mo.accordion(panels)

    return (source_notes,)


@app.cell(hide_code=True)
def _(mo, source_notes):
    mo.vstack([
        mo.md("""
        ## What evolves in a painting?

        Imagine moving one dark stroke from the surf onto a figure’s shoulder.
        How does the program decide whether to keep it? All three approaches
        **propose a change, render the result and keep it only if the score improves**.
        They differ in where they look for improvements and what they score.

        | Approach | Where to try a stroke | What counts as an improvement |
        |---|---|---|
        | Original Jupyter | Start anywhere, then favor edges or a supplied mask | Smaller total brightness error against the photo |
        | V2 | Same broad-to-fine schedule, with cached sampling and a seeded generator | Same error against the photo |
        | Adaptive V2 | Favor distinctive shapes that still need work | Smaller error against a target softened in quieter areas |

        **One stroke has six genes.** In the original `DNA.initRandom`, a list
        stores shade, y, x, scale, angle and brush number. V2 names those fields
        in `BrushStroke`. A stage’s DNA holds ten strokes in drawing order.
        Overlapping strokes can cover each other, so the engine evaluates them together.

        **One generation** gives each of the ten strokes one mutation attempt.
        An accepted change immediately becomes part of the next attempt.
        **One stage** starts with ten new strokes over the previous canvas.
        After the last generation, that result becomes the next canvas.
        Earlier marks can be painted over, but their genes are no longer edited.

        **Is this a genetic algorithm?** It belongs to the evolutionary family.
        A precise description is mutation-only hill climbing, similar to a
        (1+1) evolutionary algorithm. One current solution competes with one
        child at a time. The ten strokes form a single solution. There is no
        population of ten competing paintings and no crossover between parents.

        For a worked example in a different domain, see the
        [one-parent mutation and selection rules on page 4](https://arxiv.org/pdf/math/0308237#page=4).

        Expand any code panel below to read the actual definition from this checkout.
        """),
        source_notes("genetic_drawing.py", "DNA.initRandom", "DNA.evolveDNASeq", "DNA.__evolveDNA"),
        source_notes("genetic_drawing_v2.py", "BrushStroke", "GeneticDrawingV2._evolve_stage"),
    ])
    return


@app.cell(hide_code=True)
def _(mo, source_notes):
    mo.vstack([
        mo.md("""
        ## 1 · The original algorithm follows edges

        **Where does the picture change brightness?** Imagine scanning from dark
        sand to white foam. Sobel estimates the horizontal and vertical changes
        in brightness. In `_imgGradient`, `cv2.cartToPolar` turns those two
        numbers into a strength and a direction. The gradient points across
        the shoreline. Adding 90° gives a direction along it.

        The original uses that information twice. For **orientation**, raising
        normalized strength to 0.3 gives even faint contours some influence.
        A stronger contour allows less random rotation. For **placement**,
        `create_sampling_mask` samples uniformly for the first fifth of a pass.
        It then blurs the edge strengths, gradually narrowing the blur. At first
        a stroke can land anywhere near the surf. Later it tends to land on
        the boundary itself. A supplied mask takes over placement immediately.

        **What wins?** In `DNA.__calcError`, two unsigned subtractions capture
        pixels that are too light and too dark. Adding them and summing gives
        the L1 error, the sum of absolute brightness differences. If the target
        is 100 and the painting is 130, that pixel contributes 30. Moving it to
        110 saves 20 points. The same improvement on a wave or an eye earns
        exactly the same credit. A mask changes where trials happen, not the score.

        Read more in OpenCV’s [Image Gradients](https://docs.opencv.org/4.x/d5/d0f/tutorial_py_gradients.html)
        and [Smoothing Images](https://docs.opencv.org/4.x/d4/d13/tutorial_py_filtering.html).
        """),
        source_notes("genetic_drawing.py", "GeneticDrawing._imgGradient",
                     "GeneticDrawing.create_sampling_mask", "GeneticDrawing.calc_sampling_mask",
                     "DNA.__calcError"),
    ])
    return


@app.cell(hide_code=True)
def _(mo, source_notes):
    mo.vstack([
        mo.md("""
        ## 2 · V2 keeps the search and separates the work

        Follow a single attempt through `GeneticDrawingV2._evolve_stage`.
        **DNA** chooses which fields to change. **Renderer** paints the proposed
        sequence onto a copy of the stage’s starting canvas. **GeneticDrawingV2**
        compares the result with the target using `cv2.norm(..., cv2.NORM_L1)`.
        When the score fails to decrease, `dna.strokes[i] = parent` restores
        the stroke. The frozen `BrushStroke` lets us keep that parent intact.

        V2 keeps the original quadratic brush schedule. For the first pass,
        `_brush_sizes` starts with scales from 0.3 to 0.7 and ends at 0.1 to 0.3.
        The detail pass uses a smaller range. In ordinary V2, a stroke over the
        sky and one over a face draw from the same range at a given stage.

        **Why can two versions look different?** The original mixes wall-clock
        time into its seeds and samples positions with NumPy. V2 uses one
        `random.Random(seed)` stream. It discovers readable brushes in sorted
        order and preserves rotated corners that the old fixed bounds could clip.
        The same scoring rule can lead to different paintings. In this notebook,
        the original runs `GeneticDrawing` from `genetic_drawing.py`, just like
        `GeneticDrawing.ipynb`. The other two runs use V2’s engine.
        """),
        source_notes("genetic_drawing_v2.py", "GeneticDrawingV2.__init__",
                     "GeneticDrawingV2._brush_sizes", "GeneticDrawingV2._stage_mask",
                     "Renderer.render", "DNA.mutate"),
    ])
    return


@app.cell(hide_code=True)
def _(mo, source_notes):
    mo.vstack([
        mo.md("""
        ## 3 · Adaptive V2 asks what deserves detail

        A patch of breaking waves can have more edges than the three people
        on the beach. Try squinting at the beach photo. Individual ripples fade,
        while the figures still read as a group. `attention.py` approximates
        that exercise by analyzing a copy capped at 512 pixels on its long side
        with Gaussian blur scales of **1, 2.5 and 6 pixels**. The painting
        retains the original resolution.

        ### Five clues from the photograph

        **Sobel · Where are the boundaries?** In `measure_cues`, look for
        `edge = cv2.magnitude(dx, dy) * sigma`. The derivatives come from
        a smoothed image at each scale. Multiplication by the scale compensates
        for weaker gradients after smoothing. This cue affects placement.
        V2’s original gradient angles still guide rotation.

        **Difference of Gaussians · What survives at this size?**
        `cv2.absdiff(center, blur(gray, 2 * sigma))` compares two nearby
        blur levels. Fine grain may already have vanished in both. A broad,
        even shadow looks similar in both. A narrow shadow beneath a hat brim
        can change considerably, producing a strong response.
        See [scikit-image’s Difference of Gaussians explanation](https://scikit-image.org/docs/stable/api/skimage.filters.html#skimage.filters.difference_of_gaussians).

        **Local contrast · How varied is a neighborhood?** Slide a square
        window across the image. A patch of nearly uniform sky has a small
        spread of values. A window spanning a dark coat and bright sand has
        a large spread. Two box averages give the variance, the mean of the
        squares minus the square of the mean. `np.sqrt(np.maximum(variance, 0))`
        turns it into standard deviation and guards against rounding errors.
        See OpenCV’s [box and Gaussian filters](https://docs.opencv.org/4.x/d4/d86/group__imgproc__filter.html).

        **Color · What would grayscale hide?** A red umbrella and green grass
        can have equal brightness. The code compares the two YCrCb chroma
        channels across neighborhoods and boosts the response with HSV saturation.
        Color can attract strokes even though the brush paints gray. An equal-brightness
        boundary may still disappear in the result. On the grayscale beach,
        expect a dark color map. See [OpenCV color conversions](https://docs.opencv.org/4.x/de/d25/imgproc_color_conversions.html).

        **Center-surround · What stands out from its surroundings?** Like DoG,
        this compares blurred images. Here the broader blur is five times
        the local scale. The code then smooths the absolute difference to
        group nearby responses. Think of a dark silhouette against bright water.
        “Center” means the neighborhood around each pixel, anywhere in the frame.
        For the broader idea, see [Itti, Koch and Niebur on visual attention](https://sites.krieger.jhu.edu/cns/files/2021/08/Itti_etal98.pdf).
        Our implementation uses a simplified combination of cues.
        """),
        source_notes("attention.py", "measure_cues", "blur", "normalize"),
    ])
    return


@app.cell(hide_code=True)
def _(mo, source_notes):
    mo.vstack([
        mo.md("""
        ## From visual clues to brush decisions

        **How do we keep leaves and foam from taking over?** Near the end of
        `measure_cues`, compare `fine` with `coarse`. When much of the variation
        disappears under mild smoothing, `coherence` falls and reduces every
        cue there. A shape that persists across scales keeps more weight.
        This heuristic can still favor a bright collar over a face.

        **What stays fixed?** `normalize` divides by the 98th percentile or
        a minimum scale, whichever is larger, then clips to 0–1. This keeps
        one extreme pixel from setting the range and avoids amplifying faint noise.
        The default mix is 18% edges, 16% DoG, 18% contrast, 16% color and
        32% center-surround. These are artistic choices you can tune in
        `AttentionSettings`. We blend 70% local evidence with 30% broader
        context. The separate **Center bias** slider favors the middle of the
        photograph. Try zero for an off-center subject.

        **What changes as we paint?** The sixth clue is reconstruction error.
        `Attention.__init__` softens the target where source importance is low.
        At each stage, `Attention.refine` compares blurred versions of that
        target and the latest canvas. An absolute difference of 32 gray levels
        gives an error of 0.5. Differences of 64 or more give 1.

        At the default error weight, **priority = importance × (0.55 + 0.45 × error)**.
        An unfinished eye with importance 0.90 and error 1 keeps priority 0.90.
        Once matched, it drops to 0.495. Unfinished foliage with importance 0.15
        can reach only 0.15. Setting **Error weight** to zero freezes this priority.
        Within a stage, each mutation still competes on the full L1 score against
        the softened target. The priority map guides proposals.

        ### What happens to a 100-pixel brush?

        These examples use full focus in the detail pass. Sampling weights are
        relative chances for individual pixels before normalization.

        | Current priority | Nominal brush width | Sampling weight | Chance of a local move when position mutates |
        |---|---:|---:|---:|
        | 0 · quiet sand | 120 px | 0.025 | 0% |
        | 0.5 · partial detail | 80 px | 0.275 | 50% |
        | 1 · focal contour | 40 px | 1.025 | 100% |

        In `generate`, placement shifts gradually toward `0.025 + priority²`.
        A peak pixel then has 41 times the sampling weight of a quiet pixel.
        `DNA.size` scales the brush and `DNA.rotation` reduces angular variation
        by up to 85% on top of the original edge guidance. `DNA.mutate` can
        nudge a mark by up to six pixels per axis on this beach image.
        After moving, it updates scale and angle for the new location.

        **Try it.** Choose Beach, uncheck the mask and start drawing. Compare the
        figures with the foam. Then inspect the source importance and last
        stage priority maps above. Where the latter is dimmer, the canvas
        already matches the softened target more closely.
        """),
        source_notes("attention.py", "AttentionSettings", "Attention.__init__", "Attention.refine"),
        source_notes("genetic_drawing_v2.py", "GeneticDrawingV2.generate",
                     "DNA.size", "DNA.rotation", "DNA.mutate"),
    ])
    return


@app.cell(hide_code=True)
def _(mo, source_notes):
    mo.vstack([
        mo.md("""
        ## Performance · Where did the time go?

        The two passes give **3,200 generations × 10 strokes = 32,000 mutation
        attempts**. Each trial renders all ten current strokes. That gives
        320,000 brush draws, plus the initial render of each stage.
        Moving repeated work out of that loop matters.

        | Local benchmark on `example.jpg` | Original | V2 with mask | Speedup |
        |---|---:|---:|---:|
        | First pass · 100 × 20 | 97.94 s | 13.97 s | 7.01× |
        | Detail pass · 40 × 30 | 43.36 s | 2.70 s | 16.07× |
        | **Total** | **141.30 s** | **16.67 s** | **8.47×** |

        One sequential run per engine used ten strokes per stage and `mask.jpg`
        for detail. Timing included initialization and excluded imports, previews
        and export. Jupyter was running concurrently. The engines used
        different random choices and brush sets.
        They do not time adaptive mode or isolate the contribution of each change.

        **1 · Sample a position without rebuilding an image-sized table.**
        The original `util_sample_from_img` creates coordinates and normalizes
        all 246,000 pixel weights on every masked draw. V2’s `DNA.__init__`
        builds a cumulative sum once per stage. For weights 2, 3 and 5, the
        cumulative cutoffs are 0.2, 0.5 and 1. A random draw of 0.38 selects
        the second pixel. `DNA.position` uses binary search and converts the
        index back to x and y. See [NumPy searchsorted](https://numpy.org/doc/stable/reference/generated/numpy.searchsorted.html).

        **2 · Prepare the brushes once.** Original DNA loads color brush images
        at each stage. Each draw resizes, rotates, converts to gray and creates
        floating-point arrays. V2’s renderer keeps normalized float32 masks for
        both passes. `draw_brushstroke` combines scale and rotation in one
        affine transform, clips the bounds to the canvas and blends just that
        rectangle. This also removes the old full-canvas padding step.
        See [OpenCV geometric transformations](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html).

        **3 · Reuse the edges and simplify each trial.** The original recomputes
        Sobel strengths for each automatic mask and copies the DNA sequence for
        each candidate. V2 caches edges, replaces one stroke and restores it
        on rejection. OpenCV’s L1 norm replaces two subtractions, an addition
        and a sum. V2 still copies a canvas and scores the whole image per trial.
        See [OpenCV array operations](https://docs.opencv.org/4.x/d2/de8/group__core__array.html).

        **4 · Keep the live preview responsive.** In this notebook, expand the
        `paint` cell in edit mode and look at `_run_pass.update`. It sends
        up to 15 JPEG previews per second. `DrawingPreview` in `drawing_preview.py`
        keeps one canvas mounted and draws each frame after decoding. When the
        browser falls behind, it skips stale previews. All generations still
        run and the saved PNGs use the original canvas pixels. Preview throttling affects the interactive
        experience and was excluded from the benchmark above.
        """),
        source_notes("drawing_preview.py", "DrawingPreview"),
        source_notes("genetic_drawing.py", "util_sample_from_img", "DNA.preload_brushes",
                     "DNA.drawAll", "DNA.__drawDNA"),
        source_notes("genetic_drawing_v2.py", "DNA.__init__", "DNA.position",
                     "Renderer.preload_brushes", "Renderer.draw_brushstroke"),
    ])
    return


if __name__ == "__main__":
    app.run()
