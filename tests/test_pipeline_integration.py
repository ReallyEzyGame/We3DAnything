"""Integration tests for the We3DAnything v3.0 Split-and-Assemble pipeline.

Exercises the real process boundary orchestrated by src/run_pipeline.py:
  Input Image -> Stage 1 (stage1_extract.py + utils/mask_ops.py)
              -> Stage 2 (stage2_3d_modeling.py)
              -> Blender Scene Assembly (blender_tools/assemble_scene.py)
              -> Blender QA (blender_tools/inspect_and_render.py)
"""

import csv
import json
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

from tests.blender_stub import (
    FakeMeshData,
    FakeObject,
    load_assemble_scene,
    load_inspect_and_render,
)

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
                    boxes = torch.tensor(
                        [
                            [w * 0.10, h * 0.20, w * 0.45, h * 0.70],
                            [w * 0.55, h * 0.25, w * 0.90, h * 0.75],
                        ],
                        dtype=torch.float32,
                    )
                    return [
                        {
                            "boxes": boxes,
                            "text_labels": ["apple", "platter"],
                            "scores": torch.tensor([0.88, 0.74]),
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
                    # Box 0: 20x20 object with a 1-px pinhole (filled)
                    masks[0, 1, 10:30, 6:26] = True
                    masks[0, 1, 20, 15] = False
                    # Box 1: non-overlapping ring object with a large hollow opening (preserved)
                    if n > 1:
                        masks[1, 2, 12:36, 36:60] = True
                        masks[1, 2, 18:30, 42:54] = False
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


            class DPTImageProcessor:
                @classmethod
                def from_pretrained(cls, model_id):
                    return cls()

                def __call__(self, images, return_tensors="pt"):
                    w, h = images.size
                    return _Batch(h=h, w=w)


            class AutoModelForDepthEstimation:
                @classmethod
                def from_pretrained(cls, model_id):
                    return cls()

                def to(self, device):
                    return self

                def __call__(self, **kwargs):
                    h, w = kwargs["h"], kwargs["w"]
                    disp = torch.linspace(1.0, 0.0, steps=w, dtype=torch.float32).unsqueeze(0).repeat(h, 1)
                    return SimpleNamespace(predicted_depth=disp.unsqueeze(0))
            """
        ),
        encoding="utf-8",
    )


def _write_fake_hunyuan_repo(hunyuan_dir: Path) -> None:
    """Create a fake Hunyuan3D-2 repo validating Stage 1 RGBA cutouts and exporting GLB files."""
    pkg = hunyuan_dir / "hy3dgen"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "shapegen.py").write_text(
        textwrap.dedent(
            """
            from pathlib import Path


            class _Mesh:
                def __init__(self):
                    self.vertices = [(0.0, 0.0, 0.0)] * 256
                    self.faces = [(0, 1, 2)] * 512

                def export(self, out_path):
                    Path(out_path).write_bytes(b"glTF\\x02\\x00\\x00\\x00\\x0c\\x00\\x00\\x00" + b"\\x00" * 500)


            class Hunyuan3DDiTFlowMatchingPipeline:
                @classmethod
                def from_pretrained(cls, model_id, **kwargs):
                    return cls()

                def __call__(self, image, num_inference_steps, octree_resolution, num_chunks, generator, output_type):
                    assert image.mode == "RGBA", f"Expected RGBA cutout, got {image.mode}"
                    assert image.width == image.height, f"Expected square cutout, got {image.size}"
                    assert output_type == "trimesh"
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
        env["CUDA_VISIBLE_DEVICES"] = ""
        return env

    def _create_input_image(self, path: Path) -> None:
        arr = np.full((48, 64, 3), fill_value=30, dtype=np.uint8)
        arr[10:36, 6:60] = (210, 80, 40)
        Image.fromarray(arr, mode="RGB").save(path)

    def test_end_to_end_pipeline_subprocesses_assembly_and_qa(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            deps_dir = root / "fake_deps"
            hunyuan_dir = root / "Hunyuan3D-2"
            out_dir = root / "outputs" / "scenes"
            input_img = root / "still_life.png"

            _write_fake_transformers_module(deps_dir)
            _write_fake_hunyuan_repo(hunyuan_dir)
            self._create_input_image(input_img)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(PIPELINE_SCRIPT),
                    "--image",
                    str(input_img),
                    "--prompt",
                    "Apple, Platter",
                    "--out-dir",
                    str(out_dir),
                    "--hunyuan-dir",
                    str(hunyuan_dir),
                    "--box-threshold",
                    "0.25",
                    "--steps",
                    "10",
                    "--octree-resolution",
                    "64",
                ],
                env=self._build_env(deps_dir),
                capture_output=True,
                text=True,
                check=False,
            )

            self.assertEqual(proc.returncode, 0, msg=f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")

            scene_dir = out_dir / "still_life"
            layout_path = scene_dir / "layout.json"
            self.assertTrue(layout_path.exists())
            self.assertTrue((scene_dir / "scene_instances_overlay.png").exists())
            self.assertTrue((scene_dir / "depth_preview.png").exists())

            layout = json.loads(layout_path.read_text(encoding="utf-8"))
            self.assertEqual(len(layout["objects"]), 2)
            for obj in layout["objects"]:
                self.assertTrue((scene_dir / obj["cutout_rgba"]).exists())
                self.assertTrue((scene_dir / obj["mesh_glb"]).exists())
                self.assertEqual(obj["faces"], 512)
                self.assertIn("runtime_sec", obj)

            # Verify pinhole filled on apple cutout while hollow opening preserved on platter cutout
            with Image.open(scene_dir / layout["objects"][0]["cutout_rgba"]) as apple_rgba:
                arr0 = np.array(apple_rgba)
                self.assertEqual(int(arr0[arr0.shape[0] // 2, arr0.shape[1] // 2, 3]), 255)
            with Image.open(scene_dir / layout["objects"][1]["cutout_rgba"]) as ring_rgba:
                arr1 = np.array(ring_rgba)
                self.assertEqual(int(arr1[arr1.shape[0] // 2, arr1.shape[1] // 2, 3]), 0)

            # Assemble scene via blender_tools/assemble_scene.py
            with load_assemble_scene() as (asm_mod, asm_state):
                asm_state.on_import = lambda fmt, path: [
                    FakeObject(Path(path).stem, FakeMeshData(num_verts=256, polygons=[3] * 512), obj_type="MESH")
                ]
                with patch.object(sys, "argv", ["blender", "--", "--scene-dir", str(scene_dir), "--render-res", "32"]):
                    asm_mod.main()

            assembled_glb = scene_dir / "assembled_scene.glb"
            self.assertTrue(assembled_glb.exists())

            # Run QA via blender_tools/inspect_and_render.py
            qa_dir = scene_dir / "qa"
            with load_inspect_and_render() as (qa_mod, qa_state):
                qa_state.on_import = lambda fmt, path: [
                    FakeObject(
                        "obj_00_apple",
                        FakeMeshData(num_verts=256, polygons=[3] * 512, edges=[(True, False)] * 768),
                        obj_type="MESH",
                    ),
                    FakeObject(
                        "obj_01_platter",
                        FakeMeshData(num_verts=256, polygons=[3] * 512, edges=[(True, False)] * 768),
                        obj_type="MESH",
                    ),
                ]
                argv = [
                    "blender",
                    "--",
                    "--input",
                    str(assembled_glb),
                    "--output",
                    str(qa_dir),
                    "--resolution",
                    "16",
                    "--samples",
                    "2",
                ]
                with patch.object(sys, "argv", argv):
                    qa_mod.main()

            with open(qa_dir / "blender_qa.csv", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["file"], "assembled_scene.glb")
            self.assertEqual(int(rows[0]["mesh_objects"]), 2)
            self.assertEqual(int(rows[0]["triangles"]), 1024)
            self.assertEqual(rows[0]["is_watertight"], "True")

    def test_pipeline_aborts_before_stage2_when_stage1_detects_nothing(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            deps_dir = root / "fake_deps"
            hunyuan_dir = root / "Hunyuan3D-2"
            out_dir = root / "outputs"
            input_img = root / "blank.png"

            _write_fake_transformers_module(deps_dir)
            _write_fake_hunyuan_repo(hunyuan_dir)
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
                    "--hunyuan-dir",
                    str(hunyuan_dir),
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
            self.assertFalse((out_dir / "blank" / "layout.json").exists())


if __name__ == "__main__":
    unittest.main()
