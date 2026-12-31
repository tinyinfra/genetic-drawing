import random
import unittest
from pathlib import Path

import cv2
import numpy as np

from attention import Attention, AttentionSettings
from genetic_drawing_v2 import DNA, GeneticDrawingV2


def analyze(source, **options):
    gray = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    return Attention(source, gray, AttentionSettings(**options))


class AttentionTests(unittest.TestCase):
    def test_flat_image_and_invalid_weight(self):
        attention = analyze(np.full((64, 48, 3), 128, np.uint8))
        self.assertLess(attention.importance.max(), 0.001)
        with self.assertRaises(ValueError):
            AttentionSettings(error=1.1)

    def test_equal_luminance_color_boundary(self):
        source = np.full((96, 128, 3), 76, np.uint8)
        source[:, 64:] = (0, 0, 255)
        attention = analyze(source)
        self.assertGreater(attention.cues["color"][:, 64].mean(), 0.2)
        self.assertLess(analyze(source, color=0).importance.max(), 0.001)

    def test_structure_beats_fine_texture(self):
        gray = np.full((160, 256), 128, np.uint8)
        gray[:, :100] = np.random.default_rng(0).integers(0, 256, (160, 100))
        gray[40:120, 160:210] = 0
        attention = analyze(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), center_bias=0)
        for cue in [*attention.cues.values(), attention.importance]:
            self.assertTrue(np.all((0 <= cue) & (cue <= 1)))
        importance = attention.importance
        self.assertGreater(importance[50:110, 157:163].mean(), 3 * importance[:, :90].mean())

    def test_residual_deprioritizes_finished_regions(self):
        source = np.zeros((100, 160, 3), np.uint8)
        source[25:75, 30:60] = source[25:75, 100:130] = 255
        attention = analyze(source)
        canvas = attention.target.copy()
        canvas[:, 80:] = 0
        priority = attention.refine(canvas)
        self.assertGreater(priority[50, 100], priority[50, 59])
        self.assertTrue(np.all(priority <= attention.importance))

    def test_stroke_scale_and_angle(self):
        priority = np.array([[0, 1]], dtype=np.float32)
        gradients = (np.zeros_like(priority), np.zeros_like(priority))
        dna = DNA(random.Random(0), gradients, priority, (1, 1), 1, 0, priority)
        self.assertAlmostEqual(dna.size(0, 0), 1.2)
        self.assertAlmostEqual(dna.size(1, 0), 0.4)
        for _ in range(20):
            stroke = dna.random_stroke()
            self.assertEqual(stroke.x, 1)
            self.assertLessEqual(abs(stroke.rotation - 90), 27.01)

    def test_repeatable_two_passes_and_mask_override(self):
        root = Path(__file__).parent
        def run():
            drawing = GeneticDrawingV2(root / "example.jpg", attention=AttentionSettings())
            drawing.generate(2, 2, 3)
            drawing.generate(2, 2, 3)
            return drawing

        drawing = run()
        np.testing.assert_array_equal(drawing.frames, run().frames)
        self.assertIsNotNone(drawing.importance)
        drawing.set_sampling_mask(root / "mask.jpg")
        drawing.generate(1, 1, 1)
        self.assertIsNone(drawing.importance)
        drawing.set_sampling_mask(None)
        drawing.generate(1, 1, 1)
        self.assertIsNotNone(drawing.importance)


if __name__ == "__main__":
    unittest.main()
