import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from genetic_drawing_v2 import BrushStroke, GeneticDrawingV2, Renderer


class RendererTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name)
        (self.path / "notes.txt").touch()

    def test_grayscale_mask_and_blending(self):
        pixels = np.array([[0, 128, 255]], dtype=np.uint8)
        cv2.imwrite(str(self.path / "wash.png"), pixels)
        renderer = Renderer(self.path)
        self.assertEqual(len(renderer.brushes), 1)
        mask = renderer.brushes[0]
        self.assertEqual(mask.dtype, np.float32)
        np.testing.assert_allclose(mask, pixels / 255)
        canvas = np.full((1, 3), 100, np.uint8)
        for color, expected in [(200, [100, 150, 200]), (0, [100, 50, 0])]:
            stroke = BrushStroke(0, 1, 0, 1, 0, color)
            np.testing.assert_array_equal(renderer.render(canvas, [stroke]), [expected])
        np.testing.assert_array_equal(canvas, [[100, 100, 100]])

    def test_rotated_rectangle_clips_at_corner(self):
        cv2.imwrite(str(self.path / "line.png"), np.full((1, 5), 255, np.uint8))
        canvas = np.zeros((4, 4), np.uint8)
        Renderer(self.path).draw_brushstroke(canvas, BrushStroke(0, 0, 0, 1, 90, 200))
        expected = np.zeros_like(canvas)
        expected[:3, 0] = 200
        np.testing.assert_array_equal(canvas, expected)

    def test_no_images(self):
        with self.assertRaisesRegex(ValueError, "No readable brush"):
            Renderer(self.path)

    def test_two_passes_reuse_brushes(self):
        root = Path(__file__).parent
        cv2.imwrite(str(self.path / "only.png"), np.full((31, 51), 255, np.uint8))
        drawing = GeneticDrawingV2(root / "example.jpg", brush_path=self.path)
        (self.path / "only.png").unlink()
        progress = []
        def record(stage, generation, image):
            progress.append((stage, generation))

        first = drawing.generate(2, 2, on_progress=record).copy()
        drawing.set_sampling_mask(str(root / "mask.jpg"))
        drawing.set_brush_range([[0.05, 0.1], [0.1, 0.2]])
        final = drawing.generate(2, 2, on_progress=record)
        self.assertEqual(progress, [(1, 1), (1, 2), (2, 1), (2, 2)] * 2)
        self.assertEqual(len(drawing.frames), 5)
        np.testing.assert_array_equal(first, drawing.frames[2])
        self.assertEqual(final.dtype, np.uint8)
        self.assertTrue(final.any())


class DrawingTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "target.png"
        cv2.imwrite(str(self.path), np.full((24, 32), 128, np.uint8))
        self.drawing = GeneticDrawingV2(self.path)

    def test_flat_target_has_finite_gradients_and_uniform_sampling(self):
        strength, angles = self.drawing.gradients
        self.assertFalse(strength.any())
        self.assertTrue(np.isfinite(angles).all())
        self.assertIsNone(self.drawing._stage_mask(0, 10))
        self.assertFalse(self.drawing._stage_mask(9, 10).any())
        self.assertEqual(self.drawing.generate(2, 2).shape, (24, 32))

    def test_custom_mask_override_and_reset(self):
        self.drawing.set_sampling_mask(self.path)
        np.testing.assert_array_equal(self.drawing._stage_mask(0, 10), self.drawing.target)
        self.drawing.set_sampling_mask(None)
        self.assertIsNone(self.drawing._stage_mask(0, 10))
        cv2.imwrite(str(self.path), np.ones((3, 3), np.uint8))
        with self.assertRaisesRegex(ValueError, "dimensions"):
            self.drawing.set_sampling_mask(self.path)

    def test_brush_schedule(self):
        np.testing.assert_allclose(self.drawing._brush_sizes(0, 100), (0.3, 0.7))
        np.testing.assert_allclose(self.drawing._brush_sizes(99, 100), (0.1, 0.3))
        self.drawing.set_brush_range([[0.05, 0.1], [0.1, 0.2]])
        np.testing.assert_allclose(self.drawing._brush_sizes(39, 40), (0.05, 0.1))


if __name__ == "__main__":
    unittest.main()
