"""Unit tests for src/stage1_extract.py."""

import json
import runpy
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import stage1_extract


class _FakeBatchEncoding(dict):
    """Minimal stand-in for HuggingFace BatchEncoding supporting .to() and attribute access."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for k, v in kwargs.items():
            setattr(self, k, v)

    def to(self, device: str):
        self.device = device
        return self


def _make_sam_mocks(h: int, w: int, masks_per_box: list[np.ndarray], iou_scores: list[list[float]]):
    n = len(masks_per_box)
    stacked = torch.stack([torch.from_numpy(m) for m in masks_per_box], dim=0)

    sam_processor = MagicMock()
    sam_processor.side_effect = lambda image, input_boxes, return_tensors: _FakeBatchEncoding(
        original_sizes=torch.tensor([[h, w]]),
        reshaped_input_sizes=torch.tensor([[h, w]]),
        input_boxes=input_boxes,
    )
    sam_processor.image_processor.post_process_masks.return_value = [stacked]

    sam_model = MagicMock()
    sam_model.to.return_value = sam_model
    sam_model.return_value = SimpleNamespace(
        pred_masks=torch.zeros((1, n, 3, h, w)),
        iou_scores=torch.tensor([iou_scores], dtype=torch.float32),
    )
    return sam_processor, sam_model


def _make_depth_mocks(disp_tensor: torch.Tensor):
    depth_processor = MagicMock()
    depth_processor.side_effect = lambda images, return_tensors: _FakeBatchEncoding(
        pixel_values=torch.zeros((1, 3, 8, 8))
    )
    depth_model = MagicMock()
    depth_model.to.return_value = depth_model
    depth_model.return_value = SimpleNamespace(predicted_depth=disp_tensor)
    return depth_processor, depth_model


class TestPromptAndDeduplicationHelpers(unittest.TestCase):
    def test_normalize_prompt_formats_and_rejects_empty(self) -> None:
        self.assertEqual(
            stage1_extract.normalize_prompt("Picnic Blanket, Fruits"),
            "picnic blanket. fruits.",
        )
        self.assertEqual(
            stage1_extract.normalize_prompt("  Chair.. ,  Table... , "),
            "chair. table.",
        )
        self.assertEqual(stage1_extract.normalize_prompt("Apple"), "apple.")
        with self.assertRaises(ValueError):
            stage1_extract.normalize_prompt("  , ... , ")

    def test_sanitize_label_removes_unsafe_path_characters(self) -> None:
        self.assertEqual(stage1_extract.sanitize_label("Cup / Mug"), "cup_mug")
        self.assertEqual(stage1_extract.sanitize_label("  ...  "), "object")

    def test_deduplicate_instances_filters_overlap_and_small_noise(self) -> None:
        m_big = np.zeros((20, 20), dtype=bool)
        m_big[2:12, 2:12] = True  # 100 px (25%)
        m_dup = m_big.copy()
        m_other = np.zeros((20, 20), dtype=bool)
        m_other[12:18, 12:18] = True  # 36 px (9%)
        m_tiny = np.zeros((20, 20), dtype=bool)
        m_tiny[0, 0] = True  # 1 / 400 = 0.0025; fails if min_area_ratio=0.01

        kept = stage1_extract.deduplicate_instances(
            [
                {"label": "low_dup", "score": 0.4, "mask": m_dup},
                {"label": "high", "score": 0.9, "mask": m_big},
                {"label": "other", "score": 0.7, "mask": m_other},
                {"label": "tiny", "score": 0.95, "mask": m_tiny},
            ],
            iou_thresh=0.6,
            min_area_ratio=0.01,
            total_pixels=400,
        )
        self.assertEqual([k["label"] for k in kept], ["high", "other"])


class TestRunDecompose(unittest.TestCase):
    def _create_sample_image(self, path: Path, size: tuple[int, int] = (40, 30)) -> None:
        Image.new("RGB", size, color=(120, 180, 60)).save(path)

    def test_happy_path_writes_cutouts_debug_previews_and_layout_json(self) -> None:
        w, h = 40, 30
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "still_life.png"
            out_dir = tmp / "scene_out"
            self._create_sample_image(img_path, size=(w, h))

            gd_processor = MagicMock()
            gd_processor.side_effect = lambda images, text, return_tensors: _FakeBatchEncoding(
                input_ids=torch.tensor([[1, 2, 3]])
            )

            def fake_post_process(outputs, input_ids, threshold=0.25, text_threshold=0.25, target_sizes=None):
                return [
                    {
                        "boxes": torch.tensor([[4.0, 4.0, 14.0, 14.0], [20.0, 10.0, 30.0, 20.0]]),
                        "text_labels": ["Apple / Fruit", "platter"],
                        "scores": torch.tensor([0.85, 0.72]),
                    }
                ]

            gd_processor.post_process_grounded_object_detection = fake_post_process
            gd_model = MagicMock()
            gd_model.to.return_value = gd_model
            gd_model.return_value = SimpleNamespace(logits="dummy")

            # Box 0 has higher disparity (closer -> rel_depth near 0.0); Box 1 lower disparity (farther -> rel_depth near 1.0)
            box0_masks = np.zeros((3, h, w), dtype=bool)
            box0_masks[2, 5:15, 5:15] = True  # 10x10
            box1_masks = np.zeros((3, h, w), dtype=bool)
            box1_masks[1, 10:20, 20:30] = True  # 10x10
            sam_processor, sam_model = _make_sam_mocks(
                h, w, [box0_masks, box1_masks], [[0.2, 0.5, 0.95], [0.3, 0.90, 0.1]]
            )

            disp = torch.zeros((1, h, w), dtype=torch.float32)
            disp[0, 5:15, 5:15] = 10.0  # nearest
            disp[0, 10:20, 20:30] = 0.0  # farthest
            depth_processor, depth_model = _make_depth_mocks(disp)

            with (
                patch.object(stage1_extract.torch.cuda, "is_available", return_value=False),
                patch.object(stage1_extract.AutoProcessor, "from_pretrained", return_value=gd_processor),
                patch.object(
                    stage1_extract.AutoModelForZeroShotObjectDetection,
                    "from_pretrained",
                    return_value=gd_model,
                ),
                patch.object(stage1_extract.SamProcessor, "from_pretrained", return_value=sam_processor),
                patch.object(stage1_extract.SamModel, "from_pretrained", return_value=sam_model),
                patch.object(stage1_extract.DPTImageProcessor, "from_pretrained", return_value=depth_processor),
                patch.object(stage1_extract.AutoModelForDepthEstimation, "from_pretrained", return_value=depth_model),
            ):
                layout_path = stage1_extract.run_decompose(
                    image_path=img_path,
                    prompt="Apple, Platter",
                    out_dir=out_dir,
                    box_threshold=0.25,
                    foreground_ratio=0.5,
                )

            self.assertEqual(layout_path, out_dir / "layout.json")
            self.assertTrue(layout_path.exists())
            self.assertTrue((out_dir / "scene_instances_overlay.png").exists())
            self.assertTrue((out_dir / "depth_preview.png").exists())

            layout = json.loads(layout_path.read_text(encoding="utf-8"))
            self.assertEqual(layout["source_image"], "still_life.png")
            self.assertEqual(layout["image_width"], w)
            self.assertEqual(layout["image_height"], h)
            self.assertEqual(len(layout["objects"]), 2)

            obj0, obj1 = layout["objects"]
            self.assertEqual(obj0["id"], "obj_00_apple_fruit")
            self.assertTrue((out_dir / obj0["cutout_rgba"]).exists())
            self.assertEqual(obj0["size_norm"], [round(10 / w, 4), round(10 / h, 4)])
            self.assertLess(obj0["rel_depth"], obj1["rel_depth"])

    def test_legacy_box_threshold_and_none_text_labels_fallback(self) -> None:
        w, h = 24, 24
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "mug.png"
            out_dir = tmp / "out"
            self._create_sample_image(img_path, size=(w, h))

            gd_processor = MagicMock()
            gd_processor.side_effect = lambda images, text, return_tensors: _FakeBatchEncoding(
                input_ids=torch.tensor([[10]])
            )
            received = {}

            def legacy_post_process(outputs, input_ids, box_threshold=0.25, text_threshold=0.25, target_sizes=None):
                received["box_threshold"] = box_threshold
                return [
                    {
                        "boxes": torch.tensor([[2.0, 2.0, 12.0, 12.0]]),
                        "text_labels": None,
                        "labels": ["coffee mug"],
                        "scores": torch.tensor([0.75]),
                    }
                ]

            gd_processor.post_process_grounded_object_detection = legacy_post_process
            gd_model = MagicMock()
            gd_model.to.return_value = gd_model

            box_masks = np.zeros((3, h, w), dtype=bool)
            box_masks[0, 4:14, 4:14] = True
            sam_processor, sam_model = _make_sam_mocks(h, w, [box_masks], [[0.9, 0.2, 0.1]])
            depth_processor, depth_model = _make_depth_mocks(torch.ones((1, h, w)))

            with (
                patch.object(stage1_extract.torch.cuda, "is_available", return_value=False),
                patch.object(stage1_extract.AutoProcessor, "from_pretrained", return_value=gd_processor),
                patch.object(
                    stage1_extract.AutoModelForZeroShotObjectDetection,
                    "from_pretrained",
                    return_value=gd_model,
                ),
                patch.object(stage1_extract.SamProcessor, "from_pretrained", return_value=sam_processor),
                patch.object(stage1_extract.SamModel, "from_pretrained", return_value=sam_model),
                patch.object(stage1_extract.DPTImageProcessor, "from_pretrained", return_value=depth_processor),
                patch.object(stage1_extract.AutoModelForDepthEstimation, "from_pretrained", return_value=depth_model),
            ):
                layout_path = stage1_extract.run_decompose(
                    image_path=img_path,
                    prompt="mug",
                    out_dir=out_dir,
                    box_threshold=0.19,
                )

            self.assertAlmostEqual(received["box_threshold"], 0.19)
            layout = json.loads(layout_path.read_text(encoding="utf-8"))
            self.assertEqual(layout["objects"][0]["label"], "coffee_mug")

    def test_raises_when_all_masks_filtered_out_before_depth(self) -> None:
        w, h = 100, 100
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "noise.png"
            out_dir = tmp / "out"
            self._create_sample_image(img_path, size=(w, h))

            gd_processor = MagicMock()
            gd_processor.side_effect = lambda images, text, return_tensors: _FakeBatchEncoding(
                input_ids=torch.tensor([[1]])
            )
            gd_processor.post_process_grounded_object_detection = lambda *a, **kw: [
                {
                    "boxes": torch.tensor([[1.0, 1.0, 2.0, 2.0]]),
                    "text_labels": ["speck"],
                    "scores": torch.tensor([0.5]),
                }
            ]
            gd_model = MagicMock()
            gd_model.to.return_value = gd_model

            # Single 1-pixel mask in 100x100 image (0.0001 < 0.002 min_area_ratio)
            tiny_masks = np.zeros((3, h, w), dtype=bool)
            tiny_masks[0, 1, 1] = True
            sam_processor, sam_model = _make_sam_mocks(h, w, [tiny_masks], [[0.9, 0.1, 0.1]])

            with (
                patch.object(stage1_extract.torch.cuda, "is_available", return_value=False),
                patch.object(stage1_extract.AutoProcessor, "from_pretrained", return_value=gd_processor),
                patch.object(
                    stage1_extract.AutoModelForZeroShotObjectDetection,
                    "from_pretrained",
                    return_value=gd_model,
                ),
                patch.object(stage1_extract.SamProcessor, "from_pretrained", return_value=sam_processor),
                patch.object(stage1_extract.SamModel, "from_pretrained", return_value=sam_model),
                patch.object(stage1_extract.DPTImageProcessor, "from_pretrained") as mock_depth,
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    stage1_extract.run_decompose(image_path=img_path, prompt="speck", out_dir=out_dir)

            self.assertIn("No valid object masks remained", str(ctx.exception))
            mock_depth.assert_not_called()

    def test_cli_entrypoint_parses_args(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "cli_test.png"
            out_dir = tmp / "out"
            self._create_sample_image(img_path, size=(20, 20))

            gd_processor = MagicMock()
            gd_processor.side_effect = lambda images, text, return_tensors: _FakeBatchEncoding(
                input_ids=torch.tensor([[1]])
            )
            gd_processor.post_process_grounded_object_detection = lambda *a, **kw: [
                {
                    "boxes": torch.tensor([[2.0, 2.0, 10.0, 10.0]]),
                    "text_labels": ["box"],
                    "scores": torch.tensor([0.9]),
                }
            ]
            gd_model = MagicMock()
            gd_model.to.return_value = gd_model
            box_masks = np.zeros((3, 20, 20), dtype=bool)
            box_masks[0, 2:10, 2:10] = True
            sam_processor, sam_model = _make_sam_mocks(20, 20, [box_masks], [[0.9, 0.1, 0.1]])
            depth_processor, depth_model = _make_depth_mocks(torch.ones((1, 20, 20)))

            argv = [
                str(SRC_DIR / "stage1_extract.py"),
                "--image",
                str(img_path),
                "--prompt",
                "box",
                "--out-dir",
                str(out_dir),
                "--box-threshold",
                "0.2",
                "--text-threshold",
                "0.3",
                "--foreground-ratio",
                "0.8",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("torch.cuda.is_available", return_value=False),
                patch("transformers.AutoProcessor.from_pretrained", return_value=gd_processor),
                patch(
                    "transformers.AutoModelForZeroShotObjectDetection.from_pretrained",
                    return_value=gd_model,
                ),
                patch("transformers.SamProcessor.from_pretrained", return_value=sam_processor),
                patch("transformers.SamModel.from_pretrained", return_value=sam_model),
                patch("transformers.DPTImageProcessor.from_pretrained", return_value=depth_processor),
                patch("transformers.AutoModelForDepthEstimation.from_pretrained", return_value=depth_model),
            ):
                runpy.run_path(str(SRC_DIR / "stage1_extract.py"), run_name="__main__")

            self.assertTrue((out_dir / "layout.json").exists())


if __name__ == "__main__":
    unittest.main()
