"""Classical visual attention for grayscale painting from a color source."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class AttentionSettings:
    edge: float = 0.18
    dog: float = 0.16
    contrast: float = 0.18
    color: float = 0.16
    saliency: float = 0.32
    error: float = 0.45
    center_bias: float = 0.55
    focus: float = 1.0

    def __post_init__(self):
        for name, value in vars(self).items():
            if not 0 <= value <= 1:
                raise ValueError(f"{name} must be between 0 and 1")


def blur(image, sigma):
    return cv2.GaussianBlur(image, (0, 0), sigma)


def normalize(signal, floor):
    # A minimum scale keeps faint noise and nearly gray colors quiet.
    return np.clip(signal / max(float(np.percentile(signal, 98)), floor), 0, 1)


def measure_cues(source):
    """Average evidence across three spatial scales, in float32 units."""
    height, width = source.shape[:2]
    scale = min(1, 512 / max(height, width))
    if scale < 1:
        size = (max(1, round(width * scale)), max(1, round(height * scale)))
        source = cv2.resize(source, size, interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
    chroma = cv2.cvtColor(source, cv2.COLOR_BGR2YCrCb)[:, :, 1:].astype(np.float32) - 128
    saturation = cv2.cvtColor(source, cv2.COLOR_BGR2HSV)[:, :, 1].astype(np.float32) / 255
    cues = dict.fromkeys(("edge", "dog", "contrast", "color", "saliency"), 0.0)
    for sigma in (1, 2.5, 6):
        center = blur(gray, sigma)
        surround = blur(gray, 5 * sigma)
        dx = cv2.Sobel(center, cv2.CV_32F, 1, 0)
        dy = cv2.Sobel(center, cv2.CV_32F, 0, 1)
        edge = cv2.magnitude(dx, dy) * sigma
        dog = cv2.absdiff(center, blur(gray, 2 * sigma))
        window = (2 * round(3 * sigma) + 1,) * 2
        mean = cv2.blur(center, window)
        variance = cv2.blur(center * center, window) - mean * mean
        contrast = np.sqrt(np.maximum(variance, 0))
        difference = blur(chroma, sigma) - blur(chroma, 5 * sigma)
        color = cv2.magnitude(difference[:, :, 0], difference[:, :, 1])
        # Pool center-surround responses so nearby strokes describe a form.
        saliency = blur(cv2.absdiff(center, surround), 1.5 * sigma)
        cues["edge"] += normalize(edge, 0.5) / 3
        cues["dog"] += normalize(dog, 0.06) / 3
        cues["contrast"] += normalize(contrast, 0.12) / 3
        cues["color"] += normalize(color, 18) * (0.5 + 0.5 * blur(saturation, sigma)) / 3
        cues["saliency"] += normalize(saliency, 0.07) / 3

    # Penalize busy patches whose contrast disappears under mild smoothing.
    fine = blur(cv2.absdiff(gray, blur(gray, 1.5)), 5)
    coarse = blur(cv2.absdiff(blur(gray, 2), blur(gray, 6)), 5)
    coherence = (coarse + 0.015) / (coarse + fine + 0.015)
    return {key: cv2.resize(blur(value * coherence, 1.5), (width, height))
            for key, value in cues.items()}


class Attention:
    def __init__(self, source, target, settings):
        self.settings = settings
        self.cues = measure_cues(source)
        combined = sum(getattr(settings, key) * cue for key, cue in self.cues.items())
        h, w = target.shape
        y, x = np.ogrid[-1:1:h * 1j, -1:1:w * 1j]
        prior = np.exp(-2 * (x * x + y * y)).astype(np.float32)
        context = blur(combined, max(1, min(h, w) / 24))
        combined = (0.7 * combined + 0.3 * context) * (1 - settings.center_bias * (1 - prior))
        self.importance = normalize(combined, 0.16)
        # Simplify low-priority shapes in the objective itself. Otherwise
        # selection still rewards mutations that copy incidental texture.
        smooth = blur(target.astype(np.float32), max(1, min(target.shape) / 85))
        mix = settings.focus * (1 - self.importance)
        self.target = np.rint(target + mix * (smooth - target)).astype(np.uint8)
        self.reference = blur(self.target, 2)

    def refine(self, canvas):
        residual = cv2.absdiff(self.reference, blur(canvas, 2)).astype(np.float32)
        error = np.minimum(residual / 64, 1)
        # Error redirects attention within the hierarchy. A noisy background
        # cannot become the focal point solely because it is unfinished.
        return self.importance * (1 - self.settings.error * (1 - error))
