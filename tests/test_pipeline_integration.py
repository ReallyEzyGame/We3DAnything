"""Integration tests for the We3DAnything end-to-end pipeline.

Exercises the real process boundary orchestrated by src/run_pipeline.py:
  Input Image -> Stage 1 (stage1_extract.py + utils/mask_ops.py)
              -> Stage 2 (stage2_triposr.py)
              -> Blender QA (blender_tools/inspect_and_render.py)
"""

import csv
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from tests.blender_stub import FakeMeshData, FakeObject, load_inspect_and_render

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
PIPELINE_SCRIPT = SRC_DIR / "run_pipeline.py"


def _write_fake_transformers_module(deps_dir: Path) -> None:
    """Create a deterministic transformers shim for Stage 1 subprocess execution."""
    deps_dir.mkdir(parents=True, exist_ok=True)
    (deps_dir / "transformers.py").write_text(
        textwrap.dedent(
            """
            from types import SimpleNamespace
            import numpy as np
            import torch


            class _Batch(dict):
                def __init__(self, **kwargs):
                    super().__init__(**kwargs)
                    for k, v in kwargs.items():
                        setattr(self, k, v)

                def to(self, device):
                    self.device = device
                    return self


            class AutoProcessor:
                @classmethod
                def from_pretrained(cls, model_id):
                    return cls()

                def __call__(self, images, text, return_tensors="pt"):
                    return _Batch(input_ids=torch.tensor([[1, 2, 3]]), prompt=text)

                def post_process_grounded_object_detection(
                    self, outputs, input_ids, threshold=0.25, text_threshold=0.25, target_sizes=None
                ):
                    if threshold > 0.8:
                        return [
                            {
                                "boxes": torch.empty((0, 4)),
                                "text_labels": [],
                                "scores": torch.empty((0,)),
                            }
                        ]
                    h, w = target_sizes[0]
                    # Two overlapping boxes covering a central region of the image
                    boxes = torch.tensor(
                        [
                            [w * 0.25, h * 0.25, w * 0.65, h * 0.65],
                            [w * 0.45, h * 0.35, w * 0.75, h * 0.75],
                        ],
                        dtype=torch.float32,
                    )
                    return [
                        {
                            "boxes": boxes,
                            "text_labels": ["object_a", "object_b"],
                            "scores": torch.tensor([0.78, 0.64]),
                        }
                    ]


            class AutoModelForZeroShotObjectDetection:
                @classmethod
                def from_pretrained(cls, model_id):
                    return cls()

                def to(self, device):
                    return self

                def __call__(self, **kwargs):
                    return SimpleNamespace(logits=torch.zeros((1, 2)))


            class _SamImageProcessor:
                def post_process_masks(self, pred_masks, original_sizes, reshaped_input_sizes):
                    h, w = int(original_sizes[0, 0]), int(original_sizes[0, 1])
                    n = pred_masks.shape[1]
                    masks = torch.zeros((n, 3, h, w), dtype=torch.bool)
                    # Box 0 best mask (index 1): rows 12..32, cols 16..40 with an internal hole
                    masks[0, 1, 12:32, 16:40] = True
                    masks[0, 1, 18:24, 24:30] = False  # internal hole to be closed by merge_masks
                    # Box 1 best mask (index 2): rows 20..36, cols 32..48
                    if n > 1:
                        masks[1, 2, 20:36, 32:48] = True
                    return [masks]


            class SamProcessor:
                def __init__(self):
                    self.image_processor = _SamImageProcessor()

                @classmethod
                def from_pretrained(cls, model_id):
                    return cls()

                def __call__(self, image, input_boxes, return_tensors="pt"):
                    w, h = image.size
                    n = len(input_boxes[0])
                    return _Batch(
                        original_sizes=torch.tensor([[h, w]]),
                        reshaped_input_sizes=torch.tensor([[h, w]]),
                        num_boxes=n,
                    )


            class SamModel:
                @classmethod
                def from_pretrained(cls, model_id):
                    return cls()

                def to(self, device):
                    return self

                def __call__(self, **kwargs):
                    n = kwargs["num_boxes"]
                    h, w = int(kwargs["original_sizes"][0, 0]), int(kwargs["original_sizes"][0, 1])
                    ious = [[0.2, 0.94, 0.4], [0.1, 0.5, 0.89]][:n]
                    return SimpleNamespace(
                        pred_masks=torch.zeros((1, n, 3, h, w)),
                        iou_scores=torch.tensor([ious], dtype=torch.float32),
                    )
            """
        ),
        encoding="utf-8",
    )


def _write_fake_triposr_repo(triposr_dir: Path) -> None:
    """Create a fake TripoSR repo that validates the Stage 1 cutout and exports a GLB file."""
    tsr_pkg = triposr_dir / "tsr"
    tsr_pkg.mkdir(parents=True, exist_ok=True)
    (tsr_pkg / "__init__.py").write_text("", encoding="utf-8")
    (tsr_pkg / "system.py").write_text(
        textwrap.dedent(
            """
            from pathlib import Path
            import numpy as np


            class _Mesh:
                def __init__(self):
                    self.vertices = [(0.0, 0.0, 0.0)] * 512
                    self.faces = [(0, 1, 2)] * 1024

                def export(self, out_path):
                    # Minimal binary GLB header ("glTF", version 2, length 12) + padding
                    Path(out_path).write_bytes(b"glTF\\x02\\x00\\x00\\x00\\x0c\\x00\\x00\\x00" + b"\\x00" * 1012)


            class _Renderer:
                def set_chunk_size(self, chunk_size):
                    assert chunk_size > 0


            class TSR:
                def __init__(self):
                    self.renderer = _Renderer()

                @classmethod
                def from_pretrained(cls, model_id, config_name, weight_name):
                    return cls()

                def to(self, device):
                    return self

                def __call__(self, images, device):
                    assert len(images) == 1
                    img = images[0]
                    assert img.mode == "RGB", f"Expected RGB cutout, got {img.mode}"
                    assert img.width == img.height, f"Expected square cutout, got {img.size}"
                    arr = np.array(img)
                    # Verify mid-gray padding around the foreground
                    assert tuple(arr[0, 0]) == (127, 127, 127), f"Expected midgray border, got {arr[0, 0]}"
                    return ["scene_code"]

                def extract_mesh(self, scene_codes, has_vertex_color=True, resolution=256):
                    assert has_vertex_color is True
                    assert resolution > 0
                    return [_Mesh()]
            """
        ),
        encoding="utf-8",
    )


class TestPipelineIntegration(unittest.TestCase):
    def _build_env(self, deps_dir: Path) -> dict[str, str]:
        env = os.environ.copy()
        existing = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{deps_dir}{os.pathsep}{existing}" if existing else str(deps_dir)
        # Ensure deterministic CPU execution regardless of host GPU
        env["CUDA_VISIBLE_DEVICES"] = ""
        return env

    def _create_input_image(self, path: Path) -> None:
        arr = np.full((48, 64, 3), fill_value=20, dtype=np.uint8)
        arr[12:36, 16:48] = (210, 80, 40)
        Image.fromarray(arr, mode="RGB").save(path)

    def test_end_to_end_pipeline_subprocesses_and_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            deps_dir = root / "fake_deps"
            triposr_dir = root / "TripoSR"
            out_dir = root / "outputs"
            input_img = root / "picnic_scene.png"

            _write_fake_transformers_module(deps_dir)
            _write_fake_triposr_repo(triposr_dir)
            self._create_input_image(input_img)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(PIPELINE_SCRIPT),
                    "--image",
                    str(input_img),
                    "--prompt",
                    "Picnic Blanket, Fruits",
                    "--out-dir",
                    str(out_dir),
                    "--triposr-dir",
                    str(triposr_dir),
                    "--box-threshold",
                    "0.25",
                    "--chunk-size",
                    "2048",
                    "--mc-resolution",
                    "64",
                ],
                env=self._build_env(deps_dir),
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("Pipeline complete!", proc.stdout)
            self.assertIn("picnic_scene.glb", proc.stdout)

            # Verify Stage 1 artifacts
            overlay_path = out_dir / "cutouts" / "picnic_scene_overlay.png"
            rgba_path = out_dir / "cutouts" / "picnic_scene_cutout_rgba.png"
            gray_path = out_dir / "cutouts" / "picnic_scene_cutout_gray.png"
            self.assertTrue(overlay_path.exists())
            self.assertTrue(rgba_path.exists())
            self.assertTrue(gray_path.exists())

            # Merged mask spans rows 12..36 (h=24), cols 16..48 (w=32) -> round(32 / 0.85) = 38
            expected_canvas = int(round(32 / 0.85))
            with (
                Image.open(overlay_path) as overlay_img,
                Image.open(rgba_path) as rgba_img,
                Image.open(gray_path) as gray_img,
            ):
                self.assertEqual(overlay_img.size, (64, 48))
                self.assertEqual(rgba_img.mode, "RGBA")
                self.assertEqual(rgba_img.width, rgba_img.height)
                self.assertEqual(rgba_img.size, (expected_canvas, expected_canvas))
                self.assertEqual(gray_img.mode, "RGB")
                self.assertEqual(gray_img.size, (expected_canvas, expected_canvas))

                # Verify internal hole in mask 0 was filled by Stage 1's merge_masks(fill_holes=True)
                rgba_arr = np.array(rgba_img)
                center_pixel = rgba_arr[expected_canvas // 2, expected_canvas // 2]
                self.assertEqual(int(center_pixel[3]), 255)

            # Verify Stage 2 artifacts
            glb_path = out_dir / "meshes" / "picnic_scene.glb"
            metrics_csv = out_dir / "metrics.csv"
            self.assertTrue(glb_path.exists())
            self.assertTrue(glb_path.read_bytes().startswith(b"glTF"))
            self.assertTrue(metrics_csv.exists())

            with open(metrics_csv, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["cutout"], "picnic_scene_cutout_gray.png")
            self.assertEqual(rows[0]["output_glb"], "picnic_scene.glb")
            self.assertEqual(int(rows[0]["vertices"]), 512)
            self.assertEqual(int(rows[0]["faces"]), 1024)
            self.assertGreater(float(rows[0]["file_size_mb"]), 0.0)

    def test_multiple_pipeline_runs_accumulate_metrics_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            deps_dir = root / "fake_deps"
            triposr_dir = root / "TripoSR"
            out_dir = root / "outputs"

            _write_fake_transformers_module(deps_dir)
            _write_fake_triposr_repo(triposr_dir)
            env = self._build_env(deps_dir)

            for stem in ("chair", "vase"):
                img_path = root / f"{stem}.png"
                self._create_input_image(img_path)
                proc = subprocess.run(
                    [
                        sys.executable,
                        str(PIPELINE_SCRIPT),
                        "--image",
                        str(img_path),
                        "--prompt",
                        stem,
                        "--out-dir",
                        str(out_dir),
                        "--triposr-dir",
                        str(triposr_dir),
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                    check=False,
                )
                self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            metrics_csv = out_dir / "metrics.csv"
            lines = metrics_csv.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 3)  # header + 2 runs
            with open(metrics_csv, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["output_glb"] for r in rows], ["chair.glb", "vase.glb"])

    def test_pipeline_aborts_before_stage2_when_stage1_detects_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            deps_dir = root / "fake_deps"
            triposr_dir = root / "TripoSR"
            out_dir = root / "outputs"
            input_img = root / "blank.png"

            _write_fake_transformers_module(deps_dir)
            _write_fake_triposr_repo(triposr_dir)
            self._create_input_image(input_img)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(PIPELINE_SCRIPT),
                    "--image",
                    str(input_img),
                    "--prompt",
                    "invisible dragon",
                    "--out-dir",
                    str(out_dir),
                    "--triposr-dir",
                    str(triposr_dir),
                    "--box-threshold",
                    "0.95",
                ],
                env=self._build_env(deps_dir),
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("No objects detected", proc.stderr)
            self.assertFalse((out_dir / "meshes" / "blank.glb").exists())
            self.assertFalse((out_dir / "metrics.csv").exists())

    def test_full_pipeline_output_feeds_into_blender_qa_tool(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            deps_dir = root / "fake_deps"
            triposr_dir = root / "TripoSR"
            out_dir = root / "outputs"
            qa_dir = out_dir / "blender_qa"
            input_img = root / "lamp.png"

            _write_fake_transformers_module(deps_dir)
            _write_fake_triposr_repo(triposr_dir)
            self._create_input_image(input_img)

            # Step 1 & 2: Run real Stage 1 -> Stage 2 pipeline
            proc = subprocess.run(
                [
                    sys.executable,
                    str(PIPELINE_SCRIPT),
                    "--image",
                    str(input_img),
                    "--prompt",
                    "lamp",
                    "--out-dir",
                    str(out_dir),
                    "--triposr-dir",
                    str(triposr_dir),
                ],
                env=self._build_env(deps_dir),
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)

            # Step 3: Feed Stage 2 meshes/ output into blender_tools/inspect_and_render.py
            with load_inspect_and_render() as (qa_mod, state):
                state.on_import = lambda fmt, path: [
                    FakeObject(
                        "LampMesh",
                        FakeMeshData(
                            num_verts=512,
                            polygons=[3] * 1024,
                            color_attributes=["Color"],
                            edges=[(True, False)] * 1536,
                        ),
                        obj_type="MESH",
                    )
                ]
                argv = [
                    "blender",
                    "--background",
                    "--python",
                    "blender_tools/inspect_and_render.py",
                    "--",
                    "--input",
                    str(out_dir / "meshes"),
                    "--output",
                    str(qa_dir),
                    "--resolution",
                    "16",
                    "--samples",
                    "4",
                ]
                with patch.object(sys, "argv", argv):
                    qa_mod.main()

            qa_csv = qa_dir / "blender_qa.csv"
            render_grid = qa_dir / "renders" / "lamp_4view.png"
            self.assertTrue(qa_csv.exists())
            self.assertTrue(render_grid.exists())

            with open(qa_csv, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["file"], "lamp.glb")
            self.assertEqual(int(rows[0]["vertices"]), 512)
            self.assertEqual(int(rows[0]["triangles"]), 1024)
            self.assertEqual(rows[0]["has_vertex_colors"], "True")
            self.assertEqual(rows[0]["render_grid"], "lamp_4view.png")


if __name__ == "__main__":
    unittest.main()
