"""Unit tests for src/stage2_3d_modeling.py."""

import json
import runpy
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import stage2_3d_modeling


def _write_fake_hunyuan_repo(hunyuan_dir: Path, glb_payload: bytes = b"glTF_FAKE_HY3D") -> None:
    pkg = hunyuan_dir / "hy3dgen"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "shapegen.py").write_text(
        textwrap.dedent(
            f"""
            from pathlib import Path

            PAYLOAD = {glb_payload!r}


            class FakeMesh:
                def __init__(self, num_verts=320, num_faces=640):
                    self.vertices = [(0.0, 0.0, 0.0)] * num_verts
                    self.faces = [(0, 1, 2)] * num_faces

                def export(self, out_path):
                    Path(out_path).write_bytes(PAYLOAD)


            class Hunyuan3DDiTFlowMatchingPipeline:
                load_calls = []
                infer_calls = []

                @classmethod
                def from_pretrained(cls, model_id, **kwargs):
                    cls.load_calls.append((model_id, kwargs))
                    return cls()

                def __call__(self, **kwargs):
                    self.__class__.infer_calls.append(kwargs)
                    idx = len(self.__class__.infer_calls)
                    return [FakeMesh(num_verts=100 * idx, num_faces=200 * idx)]
            """
        ),
        encoding="utf-8",
    )


class TestStage2Modeling(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_sys_path = list(sys.path)
        self._orig_hy3d = {
            k: v for k, v in sys.modules.items() if k == "hy3dgen" or k.startswith("hy3dgen.")
        }

    def tearDown(self) -> None:
        sys.path[:] = self._orig_sys_path
        for key in list(sys.modules.keys()):
            if key == "hy3dgen" or key.startswith("hy3dgen."):
                del sys.modules[key]
        sys.modules.update(self._orig_hy3d)

    def _clear_hy3d(self) -> None:
        for key in list(sys.modules.keys()):
            if key == "hy3dgen" or key.startswith("hy3dgen."):
                del sys.modules[key]

    def test_loads_model_once_exports_all_meshes_and_updates_layout_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            hunyuan_dir = tmp / "Hunyuan3D-2"
            _write_fake_hunyuan_repo(hunyuan_dir)
            self._clear_hy3d()

            scene_dir = tmp / "scene"
            (scene_dir / "instances").mkdir(parents=True)
            for idx, name in enumerate(("apple", "pear")):
                Image.new("RGBA", (32, 32), color=(200, 50, 50, 255)).save(
                    scene_dir / "instances" / f"obj_{idx:02d}_{name}_rgba.png"
                )

            layout_path = scene_dir / "layout.json"
            layout_path.write_text(
                json.dumps(
                    {
                        "source_image": "fruits.jpg",
                        "image_width": 100,
                        "image_height": 100,
                        "prompt": "apple. pear.",
                        "objects": [
                            {
                                "id": "obj_00_apple",
                                "label": "apple",
                                "cutout_rgba": "instances/obj_00_apple_rgba.png",
                                "mesh_glb": "meshes/obj_00_apple.glb",
                            },
                            {
                                "id": "obj_01_pear",
                                "label": "pear",
                                "cutout_rgba": "instances/obj_01_pear_rgba.png",
                                "mesh_glb": "meshes/obj_01_pear.glb",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            with patch.object(stage2_3d_modeling.torch.cuda, "is_available", return_value=False):
                stage2_3d_modeling.run_batch(
                    layout_path=layout_path,
                    hunyuan_dir=hunyuan_dir,
                    model_id="tencent/Hunyuan3D-2mini",
                    subfolder="hunyuan3d-dit-v2-mini",
                    steps=20,
                    octree_resolution=128,
                    num_chunks=8000,
                    seed=7,
                )

            from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

            self.assertEqual(len(Hunyuan3DDiTFlowMatchingPipeline.load_calls), 1)
            loaded_id, load_kw = Hunyuan3DDiTFlowMatchingPipeline.load_calls[0]
            self.assertEqual(loaded_id, "tencent/Hunyuan3D-2mini")
            self.assertEqual(load_kw["subfolder"], "hunyuan3d-dit-v2-mini")
            self.assertEqual(load_kw["variant"], "fp16")
            self.assertEqual(len(Hunyuan3DDiTFlowMatchingPipeline.infer_calls), 2)

            self.assertTrue((scene_dir / "meshes" / "obj_00_apple.glb").exists())
            self.assertTrue((scene_dir / "meshes" / "obj_01_pear.glb").exists())

            updated = json.loads(layout_path.read_text(encoding="utf-8"))
            self.assertEqual(updated["objects"][0]["vertices"], 100)
            self.assertEqual(updated["objects"][0]["faces"], 200)
            self.assertIn("runtime_sec", updated["objects"][0])
            self.assertEqual(updated["objects"][1]["vertices"], 200)
            self.assertEqual(updated["objects"][1]["faces"], 400)
            self.assertIn("runtime_sec", updated["objects"][1])

    def test_missing_layout_or_empty_objects_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            with self.assertRaises(FileNotFoundError):
                stage2_3d_modeling.run_batch(tmp / "missing.json", tmp / "Hunyuan3D-2")

            empty_layout = tmp / "layout.json"
            empty_layout.write_text(json.dumps({"objects": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                stage2_3d_modeling.run_batch(empty_layout, tmp / "Hunyuan3D-2")

    def test_cli_entrypoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            hunyuan_dir = tmp / "Hunyuan3D-2"
            _write_fake_hunyuan_repo(hunyuan_dir)
            self._clear_hy3d()

            scene_dir = tmp / "cli_scene"
            (scene_dir / "instances").mkdir(parents=True)
            Image.new("RGBA", (16, 16), color=(255, 255, 255, 255)).save(
                scene_dir / "instances" / "obj_00_mug_rgba.png"
            )
            layout_path = scene_dir / "layout.json"
            layout_path.write_text(
                json.dumps(
                    {
                        "objects": [
                            {
                                "id": "obj_00_mug",
                                "cutout_rgba": "instances/obj_00_mug_rgba.png",
                                "mesh_glb": "meshes/obj_00_mug.glb",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )

            argv = [
                str(SRC_DIR / "stage2_3d_modeling.py"),
                "--layout",
                str(layout_path),
                "--hunyuan-dir",
                str(hunyuan_dir),
                "--steps",
                "10",
                "--octree-resolution",
                "64",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("torch.cuda.is_available", return_value=False),
            ):
                runpy.run_path(str(SRC_DIR / "stage2_3d_modeling.py"), run_name="__main__")

            self.assertTrue((scene_dir / "meshes" / "obj_00_mug.glb").exists())


if __name__ == "__main__":
    unittest.main()
