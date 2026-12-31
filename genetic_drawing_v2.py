import random
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from attention import Attention, AttentionSettings

DEFAULT_BRUSH_PATH = Path(__file__).parent / "brushes" / "watercolor"


def load_color(path):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image at {path}")
    return image


def load_grayscale(path):
    return cv2.cvtColor(load_color(path), cv2.COLOR_BGR2GRAY)


@dataclass(frozen=True)
class BrushStroke:
    brush_id: int
    x: int
    y: int
    size: float
    rotation: float
    color: int


class Renderer:
    def __init__(self, path):
        self.brushes = self.preload_brushes(path)

    @staticmethod
    def preload_brushes(path):
        brushes = []
        # Sort so that brush IDs are consistent across runs.
        for file in sorted(Path(path).iterdir()):
            if not file.is_file() or not cv2.haveImageReader(str(file)):
                continue
            brush = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)
            if brush is not None:
                brushes.append(brush.astype(np.float32) / 255.0)
        if not brushes:
            raise ValueError(f"No readable brush images found in {path}")
        return brushes

    def draw_brushstroke(self, canvas, stroke):
        """Scale and rotate the mask about its center, clipping to the canvas."""
        mask = self.brushes[stroke.brush_id]
        height, width = mask.shape
        center = ((width - 1) / 2, (height - 1) / 2)
        transform = cv2.getRotationMatrix2D(center, stroke.rotation, stroke.size)
        # The rotated bounds can be wider or taller than the original brush.
        a, b = abs(transform[0, 0]), abs(transform[0, 1])
        dx = round((a * width + b * height) / 2)
        dy = round((b * width + a * height) / 2)
        left, right = max(0, stroke.x - dx), min(canvas.shape[1], stroke.x + dx + 1)
        top, bottom = max(0, stroke.y - dy), min(canvas.shape[0], stroke.y + dy + 1)
        if left >= right or top >= bottom:
            return
        transform[0, 2] += stroke.x - left - center[0]
        transform[1, 2] += stroke.y - top - center[1]
        alpha = cv2.warpAffine(mask, transform, (right - left, bottom - top))
        region = canvas[top:bottom, left:right]
        region[:] = np.rint(alpha * stroke.color + (1 - alpha) * region)

    def render(self, canvas, strokes):
        image = canvas.copy()
        for stroke in strokes:
            self.draw_brushstroke(image, stroke)
        return image


class DNA:
    """A stage's brushstrokes and the rules for mutating them."""

    def __init__(self, rng, gradients, mask, sizes, brush_count, stroke_count,
                 importance=None, focus=1.0):
        self.rng = rng
        self.magnitude, self.angle = gradients
        self.importance = importance
        self.focus = focus
        self.sizes = sizes
        self.brush_count = brush_count
        # Reuse the same sampling distribution for every mutation in this stage.
        self.weights = None
        if mask is not None:
            if mask.shape != self.magnitude.shape:
                raise ValueError("The sampling mask must match the target dimensions")
            weights = np.cumsum(mask, dtype=np.float64)
            if weights[-1] > 0:
                self.weights = weights / weights[-1]
        self.strokes = [self.random_stroke() for _ in range(stroke_count)]

    def position(self):
        height, width = self.magnitude.shape
        if self.weights is None:
            return self.rng.randrange(width), self.rng.randrange(height)
        index = int(self.weights.searchsorted(self.rng.random(), side="right"))
        return index % width, index // width

    def size(self, x, y):
        size = self.rng.uniform(*self.sizes)
        if self.importance is None:
            return size
        return size * (1 + self.focus * (0.2 - 0.8 * float(self.importance[y, x])))

    def rotation(self, x, y):
        # Follow strong edges and allow more variation in flat regions.
        deviation = self.rng.randrange(-180, 180) * (1 - self.magnitude[y, x])
        if self.importance is not None:
            deviation *= 1 - 0.85 * self.focus * self.importance[y, x]
        return float(self.angle[y, x] + 90 + deviation)

    def random_stroke(self):
        x, y = self.position()
        return BrushStroke(self.rng.randrange(self.brush_count), x, y,
                           self.size(x, y), self.rotation(x, y),
                           self.rng.randrange(256))

    def mutate(self, stroke):
        fields = self.rng.sample(range(6), self.rng.randint(1, 6))
        changes = {}
        if 0 in fields:
            changes["color"] = self.rng.randrange(256)
        if 1 in fields or 2 in fields:
            if self.importance is not None and (
                self.rng.random() < self.focus * self.importance[stroke.y, stroke.x]
            ):
                # Refine promising strokes with a small, bounded movement.
                h, w = self.importance.shape
                radius = max(1, round(min(h, w) * 0.015))
                changes["x"] = min(w - 1, max(0, stroke.x + self.rng.randint(-radius, radius)))
                changes["y"] = min(h - 1, max(0, stroke.y + self.rng.randint(-radius, radius)))
            else:
                changes["x"], changes["y"] = self.position()
        moved = self.importance is not None and "x" in changes
        x, y = changes.get("x", stroke.x), changes.get("y", stroke.y)
        if 3 in fields or moved:
            changes["size"] = self.size(x, y)
        if 4 in fields or moved:
            changes["rotation"] = self.rotation(x, y)
        if 5 in fields:
            changes["brush_id"] = self.rng.randrange(self.brush_count)
        return replace(stroke, **changes)


class GeneticDrawingV2:
    """Evolve a grayscale drawing in stages, keeping one frame per stage."""

    def __init__(self, img_path, seed=0, brush_path=DEFAULT_BRUSH_PATH,
                 attention: AttentionSettings | None = None):
        source = load_color(img_path)
        self.target = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
        self.attention = Attention(source, self.target, attention) if attention and attention.focus else None
        self.importance = None
        self.renderer = Renderer(brush_path)
        self.rng = random.Random(seed)
        self.frames = [np.zeros_like(self.target)]
        self.sampling_mask = None
        self.brush_range = ((0.1, 0.3), (0.3, 0.7))

        # Compute edges once. Sampling uses raw strengths, rotation uses
        # compressed strengths so that even faint edges guide the brush.
        dx = cv2.Sobel(self.target, cv2.CV_32F, 1, 0, ksize=1)
        dy = cv2.Sobel(self.target, cv2.CV_32F, 0, 1, ksize=1)
        self.edges, angles = cv2.cartToPolar(dx, dy, angleInDegrees=True)
        strength = self.edges / max(self.edges.max(), 1.0)
        self.gradients = (strength ** 0.3, angles)

    def set_sampling_mask(self, path):
        """Pass None to resume automatic sampling."""
        mask = load_grayscale(path) if path is not None else None
        if mask is not None and mask.shape != self.target.shape:
            raise ValueError("The sampling mask must match the target dimensions")
        self.sampling_mask = mask
        self.importance = None

    def set_brush_range(self, ranges):
        """Set (end, start) scales for the smallest and largest brush."""
        minimum, maximum = ranges
        self.brush_range = (tuple(minimum), tuple(maximum))

    def _brush_sizes(self, stage, stages):
        progress = stage / max(stages - 1, 1)
        return tuple(
            start + (end - start) * progress ** 2
            for end, start in self.brush_range
        )

    def _stage_mask(self, stage, stages):
        if self.sampling_mask is not None:
            return self.sampling_mask

        # Start with uniform placement, then gradually focus on sharper edges.
        first = stages // 5
        if stage < first:
            return None
        progress = (stage - first) / max(stages - first - 1, 1)
        sigma = self.target.shape[0] * (0.25 * (1 - progress) + 0.005)
        if sigma <= 1:
            return self.edges
        return cv2.GaussianBlur(self.edges, (0, 0), sigma)

    def _evolve_stage(self, dna, generations):
        canvas = self.frames[-1]
        target = self.attention.target if dna.importance is not None else self.target
        best = self.renderer.render(canvas, dna.strokes)
        error = cv2.norm(best, target, cv2.NORM_L1)
        for _ in range(generations):
            for i, parent in enumerate(dna.strokes):
                dna.strokes[i] = dna.mutate(parent)
                candidate = self.renderer.render(canvas, dna.strokes)
                score = cv2.norm(candidate, target, cv2.NORM_L1)
                if score < error:
                    best, error = candidate, score
                else:
                    dna.strokes[i] = parent
            yield best

    def generate(self, stages=10, generations=100, stroke_count=10, on_progress=None):
        if generations < 1:
            raise ValueError("Each stage needs at least one generation")
        adaptive = self.attention is not None and self.sampling_mask is None
        refining = len(self.frames) > 1
        focus = self.attention.settings.focus if adaptive else 0
        for stage in range(stages):
            if adaptive:
                # Start with broad coverage. Subsequent passes retain full focus.
                progress = stage / max(stages - 1, 1)
                strength = focus * (1 if refining else 0.15 + 0.85 * progress)
                self.importance = self.attention.refine(self.frames[-1])
                mask = 1 - strength + strength * (0.025 + self.importance ** 2)
            else:
                mask = self._stage_mask(stage, stages)
            dna = DNA(
                rng=self.rng,
                gradients=self.gradients,
                mask=mask,
                importance=self.importance,
                focus=focus,
                sizes=self._brush_sizes(stage, stages),
                brush_count=len(self.renderer.brushes),
                stroke_count=stroke_count,
            )
            for generation, frame in enumerate(self._evolve_stage(dna, generations), 1):
                if on_progress is not None:
                    on_progress(stage + 1, generation, frame)
            self.frames.append(frame)
        return self.frames[-1]
