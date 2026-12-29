import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium")


@app.cell
def _():
    import time
    from pathlib import Path

    import cv2
    import marimo as mo
    from genetic_drawing_v2 import GeneticDrawingV2

    return GeneticDrawingV2, Path, cv2, mo, time


@app.cell(hide_code=True)
def _(mo):
    draw = mo.ui.run_button(label="Start drawing", kind="success")
    mo.vstack([
        mo.md("""
        # Genetic drawing

        The first pass lays down broad strokes. The detail pass uses the
        sampling mask and smaller brushes. Both passes can take several minutes.
        """),
        draw,
    ])
    return (draw,)


@app.cell(hide_code=True)
def _(GeneticDrawingV2, draw, mo, time):
    mo.stop(not draw.value)
    mo.output.replace(mo.md("**Starting drawing…** Loading the example image."))
    gen = GeneticDrawingV2("example.jpg", seed=time.time())

    def _run_pass(label, stages, generations):
        last_preview = None

        def update(stage, generation, image):
            nonlocal last_preview
            # Sample the latest generation at 20 fps to avoid queuing images.
            now = time.monotonic()
            if last_preview is not None and now - last_preview < 0.05 and generation != generations:
                return
            last_preview = now
            completed = (stage - 1) * generations + generation
            percent = 100 * completed / (stages * generations)
            mo.output.replace(mo.vstack([
                mo.md(
                    f"**{label} · {percent:.1f}%** · Stage {stage} of {stages} "
                    f"· Generation {generation} of {generations}"
                ),
                mo.image(image, width=480),
            ]))

        return gen.generate(stages, generations, on_progress=update)

    base = _run_pass("First pass", 100, 20)
    gen.set_sampling_mask("mask.jpg")
    gen.set_brush_range([[0.05, 0.1], [0.1, 0.2]])
    final = _run_pass("Detail pass", 40, 30)
    mo.output.replace(mo.vstack([
        mo.md("**Drawing complete**"),
        mo.hstack([
            mo.image(base, caption="First pass", width="100%"),
            mo.image(final, caption="Detail pass", width="100%"),
        ]),
    ]))
    return final, gen


@app.cell(hide_code=True)
def _(mo, gen):
    save_all = mo.ui.run_button(label=f"Save all {len(gen.frames)} frames")
    save_final = mo.ui.run_button(label="Save final image only")
    mo.vstack([
        mo.md("Files are saved in `out/`. Existing files with the same names will be replaced."),
        mo.hstack([save_all, save_final], justify="start"),
    ])
    return save_all, save_final


@app.cell(hide_code=True)
def _(Path, cv2, final, mo, gen, save_all, save_final):
    mo.stop(not (save_all.value or save_final.value))
    _folder = Path("out")
    _folder.mkdir(exist_ok=True)
    _files = (
        [(f"{i:06d}.png", frame) for i, frame in enumerate(gen.frames)]
        if save_all.value else [("final.png", final)]
    )
    for _name, _image in _files:
        if not cv2.imwrite(str(_folder / _name), _image):
            raise OSError(f"Could not save {_name}")
    mo.md(f"Saved {len(_files)} image(s) to `out/`.")
    return


if __name__ == "__main__":
    app.run()
