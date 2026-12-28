"""Unit tests for src/utils/mask_ops.py."""

import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from utils.mask_ops import (
    composite_on_midgray,
    extract_cutout_rgba,
    fill_small_holes,
    merge_masks,
    save_debug_overlay,
)


class TestFillSmallHolesAndMergeMasks(unittest.TestCase):
    def test_empty_list_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            merge_masks([])

    def test_unions_multiple_masks(self) -> None:
        m1 = np.zeros((10, 10), dtype=bool)
        m2 = np.zeros((10, 10), dtype=bool)
        m1[1:4, 1:4] = True
        m2[6:9, 6:9] = True

        merged = merge_masks([m1, m2], fill_holes=False)

        self.assertEqual(merged.dtype, np.bool_)
        self.assertEqual(merged.shape, (10, 10))
        self.assertTrue(np.array_equal(merged, m1 | m2))

    def test_fills_tiny_pinhole_while_preserving_hollow_opening(self) -> None:
        # 40x40 foreground square = 1600 px -> max_hole_ratio=0.005 allows holes up to 8 px
        mask = np.zeros((50, 50), dtype=bool)
        mask[5:45, 5:45] = True
        # Tiny 2x2 pinhole (4 px <= 8 px) -> must be filled
        mask[10:12, 10:12] = False
        # Large 10x10 hollow lens/handle opening (100 px > 8 px) -> must be preserved
        mask[25:35, 25:35] = False

        cleaned = fill_small_holes(mask, max_hole_ratio=0.005)
        self.assertTrue(np.all(cleaned[10:12, 10:12]))
        self.assertFalse(np.any(cleaned[25:35, 25:35]))

        merged = merge_masks([mask], fill_holes=True, max_hole_ratio=0.005)
        self.assertTrue(np.all(merged[10:12, 10:12]))
        self.assertFalse(np.any(merged[25:35, 25:35]))

    def test_zero_ratio_or_empty_mask_returns_unchanged(self) -> None:
        empty = np.zeros((8, 8), dtype=bool)
        self.assertFalse(fill_small_holes(empty).any())

        ring = np.ones((8, 8), dtype=bool)
        ring[3:5, 3:5] = False
        self.assertTrue(np.array_equal(fill_small_holes(ring, max_hole_ratio=0.0), ring))

    def test_accepts_uint8_masks_and_returns_bool(self) -> None:
        m1 = np.zeros((6, 6), dtype=np.uint8)
        m1[2:4, 2:4] = 1

        merged = merge_masks([m1], fill_holes=True)

        self.assertEqual(merged.dtype, np.bool_)
        self.assertEqual(int(merged.sum()), 4)


class TestExtractCutoutRgba(unittest.TestCase):
    def test_crops_tightly_and_pads_to_square_canvas(self) -> None:
        img_arr = np.zeros((100, 120, 3), dtype=np.uint8)
        img_arr[10:30, 30:70] = (200, 100, 50)
        image = Image.fromarray(img_arr, mode="RGB")

        mask = np.zeros((100, 120), dtype=bool)
        mask[10:30, 30:70] = True

        cutout = extract_cutout_rgba(image, mask, foreground_ratio=0.8)
        arr = np.array(cutout)

        expected_size = int(round(40 / 0.8))  # 50
        self.assertEqual(cutout.mode, "RGBA")
        self.assertEqual(cutout.size, (expected_size, expected_size))

        pad_y = (expected_size - 20) // 2  # 15
        pad_x = (expected_size - 40) // 2  # 5

        fg_region = arr[pad_y : pad_y + 20, pad_x : pad_x + 40]
        self.assertTrue(np.all(fg_region[:, :, :3] == np.array([200, 100, 50])))
        self.assertTrue(np.all(fg_region[:, :, 3] == 255))

        self.assertTrue(np.all(arr[:pad_y, :, 3] == 0))
        self.assertTrue(np.all(arr[pad_y + 20 :, :, 3] == 0))
        self.assertTrue(np.all(arr[:, :pad_x, 3] == 0))
        self.assertTrue(np.all(arr[:, pad_x + 40 :, 3] == 0))

    def test_non_rectangular_mask_zeros_background_inside_bbox(self) -> None:
        image = Image.new("RGB", (20, 20), color=(10, 20, 30))
        mask = np.zeros((20, 20), dtype=bool)
        mask[5, 5] = True
        mask[14, 14] = True

        cutout = extract_cutout_rgba(image, mask, foreground_ratio=1.0)
        arr = np.array(cutout)

        self.assertEqual(cutout.size, (10, 10))
        self.assertEqual(arr[0, 0, 3], 255)
        self.assertEqual(arr[9, 9, 3], 255)
        self.assertEqual(arr[0, 9, 3], 0)
        self.assertEqual(arr[5, 5, 3], 0)

    def test_converts_grayscale_input_image(self) -> None:
        gray = Image.new("L", (30, 30), color=180)
        mask = np.zeros((30, 30), dtype=bool)
        mask[5:15, 5:15] = True

        cutout = extract_cutout_rgba(gray, mask, foreground_ratio=0.5)
        arr = np.array(cutout)

        self.assertEqual(cutout.mode, "RGBA")
        self.assertEqual(cutout.size, (20, 20))
        self.assertTrue(np.array_equal(arr[10, 10], np.array([180, 180, 180, 255])))

    def test_invalid_ratio_shape_or_empty_mask_raises_value_error(self) -> None:
        image = Image.new("RGB", (16, 16), color=(255, 255, 255))
        empty_mask = np.zeros((16, 16), dtype=bool)
        valid_mask = np.ones((16, 16), dtype=bool)
        wrong_shape = np.ones((8, 16), dtype=bool)

        with self.assertRaises(ValueError):
            extract_cutout_rgba(image, empty_mask)
        with self.assertRaises(ValueError):
            extract_cutout_rgba(image, valid_mask, foreground_ratio=0.0)
        with self.assertRaises(ValueError):
            extract_cutout_rgba(image, valid_mask, foreground_ratio=1.2)
        with self.assertRaises(ValueError):
            extract_cutout_rgba(image, wrong_shape)


class TestCompositeOnMidgray(unittest.TestCase):
    def test_opaque_and_transparent_pixels(self) -> None:
        arr = np.zeros((4, 4, 4), dtype=np.uint8)
        arr[:2, :, :] = [255, 0, 0, 255]
        arr[2:, :, :] = [0, 255, 0, 0]
        rgba = Image.fromarray(arr, mode="RGBA")

        composited = composite_on_midgray(rgba)
        out = np.array(composited)

        self.assertEqual(composited.mode, "RGB")
        self.assertEqual(composited.size, (4, 4))
        self.assertTrue(np.all(out[:2, :] == np.array([255, 0, 0])))
        self.assertTrue(np.all(out[2:, :] == np.array([127, 127, 127])))

    def test_semi_transparent_blending(self) -> None:
        arr = np.array([[[255, 255, 255, 128]]], dtype=np.uint8)
        rgba = Image.fromarray(arr, mode="RGBA")

        composited = composite_on_midgray(rgba)
        pixel = np.array(composited)[0, 0]

        alpha = 128.0 / 255.0
        expected_val = int((1.0 * alpha + (1.0 - alpha) * 0.5) * 255.0)
        self.assertTrue(np.all(pixel == expected_val))

    def test_accepts_rgb_input(self) -> None:
        rgb = Image.new("RGB", (8, 8), color=(40, 80, 120))
        composited = composite_on_midgray(rgb)
        out = np.array(composited)

        self.assertEqual(composited.mode, "RGB")
        self.assertTrue(np.all(out == np.array([40, 80, 120])))


class TestSaveDebugOverlay(unittest.TestCase):
    def test_saves_red_tinted_foreground_and_darkened_background(self) -> None:
        base_color = (100, 100, 100)
        image = Image.new("RGB", (12, 10), color=base_color)
        mask = np.zeros((10, 12), dtype=bool)
        mask[2:8, 3:9] = True

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "debug_overlay.png"
            save_debug_overlay(image, mask, out_path)

            self.assertTrue(out_path.exists())
            with Image.open(out_path) as saved:
                self.assertEqual(saved.mode, "RGB")
                self.assertEqual(saved.size, (12, 10))
                arr = np.array(saved)

            self.assertTrue(np.array_equal(arr[5, 5], np.array([162, 60, 60])))
            self.assertTrue(np.array_equal(arr[0, 0], np.array([35, 35, 35])))

            with self.assertRaises(ValueError):
                save_debug_overlay(image, np.zeros((5, 5), dtype=bool), out_path)


if __name__ == "__main__":
    unittest.main()
