"""Unit tests for blender_tools/assemble_scene.py."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tests.blender_stub import FakeMeshData, FakeObject, load_assemble_scene


class TestAssembleScene(unittest.TestCase):
    def test_assembles_multi_object_scene_unparents_helpers_and_exports_artifacts(self) -> None:
        with load_assemble_scene() as (mod, state), tempfile.TemporaryDirectory() as tmpdir:
            scene_dir = Path(tmpdir) / "still_life"
            (scene_dir / "meshes").mkdir(parents=True)
            (scene_dir / "meshes" / "obj_00_apple.glb").write_bytes(b"glTF")
            (scene_dir / "meshes" / "obj_01_platter.glb").write_bytes(b"glTF")

            (scene_dir / "layout.json").write_text(
                json.dumps(
                    {
                        "source_image": "still_life.jpg",
                        "image_width": 1000,
                        "image_height": 500,
                        "prompt": "apple. platter.",
                        "objects": [
                            {
                                "id": "obj_00_apple",
                                "mesh_glb": "meshes/obj_00_apple.glb",
                                "center_norm": [0.5, 0.5],
                                "size_norm": [0.2, 0.2],
                                "rel_depth": 0.0,
                            },
                            {
                                "id": "obj_01_platter",
                                "mesh_glb": "meshes/obj_01_platter.glb",
                                "center_norm": [0.75, 0.5],
                                "size_norm": [0.5, 0.3],
                                "rel_depth": 1.0,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            def on_import(fmt: str, filepath: str):
                helper = FakeObject("gltf_root", None, obj_type="EMPTY")
                if filepath.endswith("obj_00_apple.glb"):
                    part_a = FakeObject("apple_a", FakeMeshData(color_attributes=["Col"]), obj_type="MESH", parent=helper)
                    part_b = FakeObject("apple_b", FakeMeshData(), obj_type="MESH", parent=helper)
                    return [helper, part_a, part_b]
                return [helper, FakeObject("platter", FakeMeshData(), obj_type="MESH", parent=helper)]

            state.on_import = on_import
            argv = [
                "blender",
                "--background",
                "--python",
                "blender_tools/assemble_scene.py",
                "--",
                "--scene-dir",
                str(scene_dir),
                "--depth-near",
                "2.0",
                "--depth-far",
                "4.0",
                "--render-res",
                "100",
            ]
            with patch.object(sys, "argv", argv):
                mod.main()

            self.assertTrue((scene_dir / "assembled_scene.glb").exists())
            self.assertTrue((scene_dir / "assembled_scene.blend").exists())
            self.assertTrue((scene_dir / "assembled_preview.png").exists())

            # Helper Empty nodes must be stripped before exporting assembled_scene.glb
            self.assertEqual(len(state.export_gltf_calls), 1)
            self.assertEqual(
                state.export_gltf_calls[0]["scene_objects"],
                ["obj_00_apple", "obj_01_platter"],
            )

            # Verify .blend was saved AFTER Cycles & aspect-matched resolution (100x50) were configured
            self.assertEqual(len(state.saved_blend_calls), 1)
            self.assertEqual(state.saved_blend_calls[0]["engine"], "CYCLES")
            self.assertEqual(state.saved_blend_calls[0]["resolution"], (100, 50))

            # Verify smooth polygon shading and unparented world placement
            apple = next(o for o in state.scene_objects if o.name == "obj_00_apple")
            platter = next(o for o in state.scene_objects if o.name == "obj_01_platter")
            self.assertIsNone(apple.parent)
            self.assertTrue(all(p.use_smooth for p in apple.data.polygons))
            self.assertAlmostEqual(apple.location.x, 0.0)
            self.assertAlmostEqual(apple.location.y, 2.0)
            self.assertAlmostEqual(platter.location.y, 4.0)
            self.assertGreater(platter.location.x, 0.0)

    def test_exits_when_layout_missing_or_no_meshes_placed(self) -> None:
        with load_assemble_scene() as (mod, _), tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            with patch.object(sys, "argv", ["blender", "--", "--scene-dir", str(root)]):
                with self.assertRaises(SystemExit):
                    mod.main()

            (root / "layout.json").write_text(
                json.dumps({"image_width": 100, "image_height": 100, "objects": []}),
                encoding="utf-8",
            )
            with patch.object(sys, "argv", ["blender", "--", "--scene-dir", str(root)]):
                with self.assertRaises(SystemExit):
                    mod.main()


if __name__ == "__main__":
    unittest.main()
