"""Unit tests for src/stage1_extract.py."""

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
    """Build mocked SamProcessor and SamModel returning deterministic masks and IoU scores."""
    n = len(masks_per_box)
    # raw_masks shape expected by stage1_extract: (N, 3, H, W)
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


class TestNormalizePrompt(unittest.TestCase):
    def test_lowercases_and_splits_commas_and_periods(self) -> None:
        self.assertEqual(
            stage1_extract.normalize_prompt("Picnic Blanket, Fruits"),
            "picnic blanket. fruits.",
        )

    def test_strips_extra_whitespace_and_punctuation(self) -> None:
        self.assertEqual(
            stage1_extract.normalize_prompt("  Chair.. ,  Table... , "),
            "chair. table.",
        )

    def test_single_noun_gets_trailing_period(self) -> None:
        self.assertEqual(stage1_extract.normalize_prompt("Apple"), "apple.")

    def test_preserves_already_normalized_prompt(self) -> None:
        self.assertEqual(
            stage1_extract.normalize_prompt("red mug. wooden spoon."),
            "red mug. wooden spoon.",
        )


class TestRunExtraction(unittest.TestCase):
    def _create_sample_image(self, path: Path, size: tuple[int, int] = (40, 30)) -> None:
        img = Image.new("RGB", size, color=(120, 180, 60))
        img.save(path)

    def test_happy_path_selects_highest_iou_masks_and_writes_outputs(self) -> None:
        w, h = 40, 30
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "chair_sample.png"
            out_dir = tmp / "nested" / "cutouts"
            self._create_sample_image(img_path, size=(w, h))

            # Build Grounding DINO mocks using the newer `threshold` kwarg signature
            gd_processor = MagicMock()
            gd_processor.side_effect = lambda images, text, return_tensors: _FakeBatchEncoding(
                input_ids=torch.tensor([[1, 2, 3]])
            )
            post_calls = []

            def fake_post_process(outputs, input_ids, threshold=0.25, text_threshold=0.25, target_sizes=None):
                post_calls.append(
                    {
                        "threshold": threshold,
                        "text_threshold": text_threshold,
                        "target_sizes": target_sizes,
                    }
                )
                return [
                    {
                        "boxes": torch.tensor([[4.0, 4.0, 14.0, 14.0], [20.0, 10.0, 30.0, 20.0]]),
                        "text_labels": ["chair", "table"],
                        "scores": torch.tensor([0.82, 0.61]),
                    }
                ]

            gd_processor.post_process_grounded_object_detection = fake_post_process

            gd_model = MagicMock()
            gd_model.to.return_value = gd_model
            gd_model.return_value = SimpleNamespace(logits="dummy")

            # Build SAM mocks where best IoU is index 2 for box 0 and index 1 for box 1
            box0_masks = np.zeros((3, h, w), dtype=bool)
            box0_masks[0, 0:2, 0:2] = True  # low IoU
            box0_masks[2, 5:15, 5:15] = True  # highest IoU (0.95)

            box1_masks = np.zeros((3, h, w), dtype=bool)
            box1_masks[1, 10:20, 20:30] = True  # highest IoU (0.90)
            box1_masks[2, 0:1, 0:1] = True  # low IoU

            sam_processor, sam_model = _make_sam_mocks(
                h, w, [box0_masks, box1_masks], [[0.2, 0.5, 0.95], [0.3, 0.90, 0.1]]
            )

            with (
                patch.object(stage1_extract.torch.cuda, "is_available", return_value=False),
                patch.object(stage1_extract.torch.cuda, "empty_cache") as mock_empty_cache,
                patch.object(stage1_extract.AutoProcessor, "from_pretrained", return_value=gd_processor),
                patch.object(
                    stage1_extract.AutoModelForZeroShotObjectDetection,
                    "from_pretrained",
                    return_value=gd_model,
                ),
                patch.object(stage1_extract.SamProcessor, "from_pretrained", return_value=sam_processor),
                patch.object(stage1_extract.SamModel, "from_pretrained", return_value=sam_model),
            ):
                result = stage1_extract.run_extraction(
                    image_path=img_path,
                    prompt="Chair, Table",
                    out_dir=out_dir,
                    box_threshold=0.31,
                    text_threshold=0.22,
                    foreground_ratio=0.5,
                )

            self.assertEqual(result, out_dir / "chair_sample_cutout_gray.png")
            self.assertTrue((out_dir / "chair_sample_overlay.png").exists())
            self.assertTrue((out_dir / "chair_sample_cutout_rgba.png").exists())
            self.assertTrue((out_dir / "chair_sample_cutout_gray.png").exists())
            mock_empty_cache.assert_called_once()

            # Verify Grounding DINO post-processing arguments (target_sizes is (H, W))
            self.assertEqual(len(post_calls), 1)
            self.assertAlmostEqual(post_calls[0]["threshold"], 0.31)
            self.assertAlmostEqual(post_calls[0]["text_threshold"], 0.22)
            self.assertEqual(post_calls[0]["target_sizes"], [(h, w)])

            # Verify merged bounding box came from the highest-IoU masks (rows 5..20, cols 5..30 -> max_side=25)
            expected_canvas = int(round(25 / 0.5))  # 50
            with (
                Image.open(out_dir / "chair_sample_cutout_rgba.png") as rgba,
                Image.open(out_dir / "chair_sample_cutout_gray.png") as gray,
                Image.open(out_dir / "chair_sample_overlay.png") as overlay,
            ):
                self.assertEqual(rgba.mode, "RGBA")
                self.assertEqual(rgba.size, (expected_canvas, expected_canvas))
                self.assertEqual(gray.mode, "RGB")
                self.assertEqual(gray.size, (expected_canvas, expected_canvas))
                self.assertEqual(overlay.size, (w, h))

                # Border pixel of cutout_gray should be mid-gray (127, 127, 127)
                gray_arr = np.array(gray)
                self.assertTrue(np.array_equal(gray_arr[0, 0], np.array([127, 127, 127])))

    def test_legacy_box_threshold_signature_and_labels_fallback(self) -> None:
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

            # Older transformers signature uses `box_threshold` and returns `labels`
            def legacy_post_process(outputs, input_ids, box_threshold=0.25, text_threshold=0.25, target_sizes=None):
                received["box_threshold"] = box_threshold
                return [
                    {
                        "boxes": torch.tensor([[2.0, 2.0, 12.0, 12.0]]),
                        "labels": ["mug"],
                        "scores": torch.tensor([0.75]),
                    }
                ]

            gd_processor.post_process_grounded_object_detection = legacy_post_process
            gd_model = MagicMock()
            gd_model.to.return_value = gd_model

            box_masks = np.zeros((3, h, w), dtype=bool)
            box_masks[0, 4:14, 4:14] = True
            sam_processor, sam_model = _make_sam_mocks(h, w, [box_masks], [[0.9, 0.2, 0.1]])

            with (
                patch.object(stage1_extract.torch.cuda, "is_available", return_value=False),
                patch.object(stage1_extract.torch.cuda, "empty_cache"),
                patch.object(stage1_extract.AutoProcessor, "from_pretrained", return_value=gd_processor),
                patch.object(
                    stage1_extract.AutoModelForZeroShotObjectDetection,
                    "from_pretrained",
                    return_value=gd_model,
                ),
                patch.object(stage1_extract.SamProcessor, "from_pretrained", return_value=sam_processor),
                patch.object(stage1_extract.SamModel, "from_pretrained", return_value=sam_model),
            ):
                out_path = stage1_extract.run_extraction(
                    image_path=img_path,
                    prompt="mug",
                    out_dir=out_dir,
                    box_threshold=0.19,
                )

            self.assertAlmostEqual(received["box_threshold"], 0.19)
            self.assertTrue(out_path.exists())

    def test_no_detections_raises_runtime_error_and_skips_sam(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            img_path = tmp / "empty.png"
            out_dir = tmp / "out"
            self._create_sample_image(img_path, size=(20, 20))

            gd_processor = MagicMock()
            gd_processor.side_effect = lambda images, text, return_tensors: _FakeBatchEncoding(
                input_ids=torch.tensor([[1]])
            )

            def empty_post_process(outputs, input_ids, threshold=0.25, text_threshold=0.25, target_sizes=None):
                return [
                    {
                        "boxes": torch.empty((0, 4)),
                        "text_labels": [],
                        "scores": torch.empty((0,)),
                    }
                ]

            gd_processor.post_process_grounded_object_detection = empty_post_process
            gd_model = MagicMock()
            gd_model.to.return_value = gd_model

            with (
                patch.object(stage1_extract.torch.cuda, "is_available", return_value=False),
                patch.object(stage1_extract.AutoProcessor, "from_pretrained", return_value=gd_processor),
                patch.object(
                    stage1_extract.AutoModelForZeroShotObjectDetection,
                    "from_pretrained",
                    return_value=gd_model,
                ),
                patch.object(stage1_extract.SamProcessor, "from_pretrained") as mock_sam_proc,
            ):
                with self.assertRaises(RuntimeError) as ctx:
                    stage1_extract.run_extraction(
                        image_path=img_path,
                        prompt="unicorn",
                        out_dir=out_dir,
                    )

            self.assertIn("unicorn.", str(ctx.exception))
            self.assertIn("--box-threshold", str(ctx.exception))
            mock_sam_proc.assert_not_called()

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

            def post_fn(outputs, input_ids, threshold=0.25, text_threshold=0.25, target_sizes=None):
                return [
                    {
                        "boxes": torch.tensor([[2.0, 2.0, 10.0, 10.0]]),
                        "text_labels": ["box"],
                        "scores": torch.tensor([0.9]),
                    }
                ]

            gd_processor.post_process_grounded_object_detection = post_fn
            gd_model = MagicMock()
            gd_model.to.return_value = gd_model
            box_masks = np.zeros((3, 20, 20), dtype=bool)
            box_masks[0, 2:10, 2:10] = True
            sam_processor, sam_model = _make_sam_mocks(20, 20, [box_masks], [[0.9, 0.1, 0.1]])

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
                patch("torch.cuda.empty_cache"),
                patch("transformers.AutoProcessor.from_pretrained", return_value=gd_processor),
                patch(
                    "transformers.AutoModelForZeroShotObjectDetection.from_pretrained",
                    return_value=gd_model,
                ),
                patch("transformers.SamProcessor.from_pretrained", return_value=sam_processor),
                patch("transformers.SamModel.from_pretrained", return_value=sam_model),
            ):
                runpy.run_path(str(SRC_DIR / "stage1_extract.py"), run_name="__main__")

            self.assertTrue((out_dir / "cli_test_cutout_gray.png").exists())


if __name__ == "__main__":
    unittest.main()
