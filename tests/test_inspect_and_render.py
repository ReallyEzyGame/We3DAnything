"""Unit tests for blender_tools/inspect_and_render.py."""

import csv
import io
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from tests.blender_stub import (
    FakeMaterial,
    FakeMatrix,
    FakeMeshData,
    FakeObject,
    FakeVector,
    load_inspect_and_render,
)


class TestParseArgs(unittest.TestCase):
    def test_parses_arguments_after_double_dash_with_defaults(self) -> None:
        with load_inspect_and_render() as (mod, _):
            argv = [
                "blender",
                "--background",
                "--python",
                "blender_tools/inspect_and_render.py",
                "--",
                "--input",
                "data/outputs/meshes",
                "--output",
                "data/outputs/blender_qa",
            ]
            with patch.object(sys, "argv", argv):
                args = mod.parse_args()

        self.assertEqual(args.input, Path("data/outputs/meshes"))
        self.assertEqual(args.output, Path("data/outputs/blender_qa"))
        self.assertEqual(args.resolution, 512)
        self.assertEqual(args.samples, 16)
        self.assertAlmostEqual(args.elevation, 22.0)
        self.assertAlmostEqual(args.distance, 3.0)
        self.assertFalse(args.keep_individual)
        self.assertEqual(args.engine, "CYCLES")

    def test_parses_custom_flags_and_rejects_invalid_engine(self) -> None:
        with load_inspect_and_render() as (mod, _):
            argv = [
                "blender",
                "--",
                "--input",
                "/tmp/a.glb",
                "--output",
                "/tmp/out",
                "--resolution",
                "256",
                "--samples",
                "8",
                "--elevation",
                "30",
                "--distance",
                "4.5",
                "--keep-individual",
                "--engine",
                "EEVEE",
            ]
            with patch.object(sys, "argv", argv):
                args = mod.parse_args()

            self.assertEqual(args.resolution, 256)
            self.assertEqual(args.samples, 8)
            self.assertAlmostEqual(args.elevation, 30.0)
            self.assertAlmostEqual(args.distance, 4.5)
            self.assertTrue(args.keep_individual)
            self.assertEqual(args.engine, "EEVEE")

            bad_argv = ["blender", "--", "--input", "a.glb", "--output", "out", "--engine", "INVALID"]
            with patch.object(sys, "argv", bad_argv), patch("sys.stderr", new_callable=io.StringIO):
                with self.assertRaises(SystemExit):
                    mod.parse_args()

    def test_missing_double_dash_exits_due_to_missing_required_args(self) -> None:
        with load_inspect_and_render() as (mod, _):
            with (
                patch.object(sys, "argv", ["blender", "--background"]),
                patch("sys.stderr", new_callable=io.StringIO),
            ):
                with self.assertRaises(SystemExit):
                    mod.parse_args()


class TestCollectMeshFiles(unittest.TestCase):
    def test_single_file_returns_list_of_one(self) -> None:
        with load_inspect_and_render() as (mod, _), tempfile.TemporaryDirectory() as tmpdir:
            mesh = Path(tmpdir) / "chair.glb"
            mesh.write_bytes(b"glTF")
            self.assertEqual(mod.collect_mesh_files(mesh), [mesh])

    def test_directory_collects_supported_extensions_recursively_and_sorted(self) -> None:
        with load_inspect_and_render() as (mod, _), tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            sub = root / "nested"
            sub.mkdir()

            f_glb = root / "b.GLB"
            f_gltf = sub / "a.gltf"
            f_obj = root / "c.obj"
            f_ignored = root / "notes.txt"
            f_png = sub / "preview.png"
            for p in (f_glb, f_gltf, f_obj, f_ignored, f_png):
                p.write_bytes(b"data")

            found = mod.collect_mesh_files(root)
            self.assertEqual(found, sorted([f_glb, f_gltf, f_obj]))

    def test_empty_directory_returns_empty_list(self) -> None:
        with load_inspect_and_render() as (mod, _), tempfile.TemporaryDirectory() as tmpdir:
            self.assertEqual(mod.collect_mesh_files(Path(tmpdir)), [])


class TestImportAndMaterial(unittest.TestCase):
    def test_reset_scene_calls_factory_settings(self) -> None:
        with load_inspect_and_render() as (mod, state):
            mod.reset_scene()
            self.assertEqual(state.reset_calls, 1)

    def test_import_mesh_file_routes_by_extension_and_filters_to_mesh_objects(self) -> None:
        with load_inspect_and_render() as (mod, state):
            mesh_obj = FakeObject("Chair", FakeMeshData(), obj_type="MESH")
            light_obj = FakeObject("Lamp", None, obj_type="LIGHT")
            state.on_import = lambda fmt, path: [mesh_obj, light_obj]

            # GLB
            res = mod.import_mesh_file(Path("model.glb"))
            self.assertEqual(res, [mesh_obj])
            self.assertEqual(state.import_calls[-1], ("import_scene.gltf", "model.glb"))

            # GLTF
            state._init_scene()
            mod.bpy.context.scene = state.scene
            mod.import_mesh_file(Path("scene.GLTF"))
            self.assertEqual(state.import_calls[-1], ("import_scene.gltf", "scene.GLTF"))

            # OBJ using modern wm.obj_import
            state._init_scene()
            mod.bpy.context.scene = state.scene
            mod.import_mesh_file(Path("shape.obj"))
            self.assertEqual(state.import_calls[-1], ("wm.obj_import", "shape.obj"))

            # OBJ fallback when wm.obj_import is absent
            delattr(mod.bpy.ops.wm, "obj_import")
            state._init_scene()
            mod.bpy.context.scene = state.scene
            mod.import_mesh_file(Path("legacy.obj"))
            self.assertEqual(state.import_calls[-1], ("import_scene.obj", "legacy.obj"))

            # Unsupported extension
            with self.assertRaises(ValueError):
                mod.import_mesh_file(Path("model.fbx"))

    def test_ensure_renderable_material_skips_when_material_present(self) -> None:
        with load_inspect_and_render() as (mod, state):
            existing = FakeMaterial("Existing")
            obj = FakeObject("Mesh", FakeMeshData(materials=[existing]), obj_type="MESH")
            mod.ensure_renderable_material(obj)
            self.assertEqual(obj.data.materials, [existing])
            self.assertEqual(len(state.created_materials), 0)

    def test_ensure_renderable_material_wires_vertex_color_attribute(self) -> None:
        with load_inspect_and_render() as (mod, state):
            obj = FakeObject("VColMesh", FakeMeshData(color_attributes=["Col"]), obj_type="MESH")
            mod.ensure_renderable_material(obj)

            self.assertEqual(len(obj.data.materials), 1)
            mat = obj.data.materials[0]
            self.assertTrue(mat.use_nodes)
            bsdf = mat.node_tree.nodes.get("Principled BSDF")
            self.assertAlmostEqual(bsdf.inputs["Roughness"].default_value, 0.65)
            self.assertEqual(len(mat.node_tree.nodes.created), 1)
            attr_node = mat.node_tree.nodes.created[0]
            self.assertEqual(attr_node.type, "ShaderNodeAttribute")
            self.assertEqual(attr_node.attribute_name, "Col")
            self.assertEqual(len(mat.node_tree.links.connections), 1)

    def test_ensure_renderable_material_uses_neutral_clay_fallback(self) -> None:
        with load_inspect_and_render() as (mod, _):
            obj = FakeObject("ClayMesh", FakeMeshData(color_attributes=[]), obj_type="MESH")
            mod.ensure_renderable_material(obj)

            self.assertEqual(len(obj.data.materials), 1)
            bsdf = obj.data.materials[0].node_tree.nodes.get("Principled BSDF")
            self.assertEqual(bsdf.inputs["Base Color"].default_value, (0.72, 0.72, 0.74, 1.0))


class TestInspectAndNormalize(unittest.TestCase):
    def test_inspect_meshes_aggregates_stats_world_bbox_and_topology(self) -> None:
        with load_inspect_and_render() as (mod, _):
            # Mesh 1: watertight, shifted +2 on X, has UVs, 1 quad (2 tris) + 2 tris = 4 tris
            m1 = FakeMeshData(
                num_verts=10,
                polygons=[4, 3, 3],
                uv_layers=["UVMap"],
                color_attributes=[],
                edges=[(True, False)] * 12,
                loose_verts=0,
            )
            obj1 = FakeObject(
                "Part1",
                m1,
                obj_type="MESH",
                bound_box=[(-1, -1, -1), (1, 1, 1)],
                matrix_world=FakeMatrix.translation((2.0, 0.0, 0.0)),
            )

            # Mesh 2: non-watertight, shifted -2 on X, has vertex colors, 1 pentagon (3 tris)
            m2 = FakeMeshData(
                num_verts=7,
                polygons=[5],
                uv_layers=[],
                color_attributes=["Color"],
                edges=[(True, False), (False, True), (True, True)],
                loose_verts=2,
            )
            obj2 = FakeObject(
                "Part2",
                m2,
                obj_type="MESH",
                bound_box=[(-1, -2, -0.5), (1, 2, 0.5)],
                matrix_world=FakeMatrix.translation((-2.0, 0.0, 0.0)),
            )

            stats = mod.inspect_meshes([obj1, obj2])

            self.assertEqual(stats["mesh_objects"], 2)
            self.assertEqual(stats["vertices"], 17)
            self.assertEqual(stats["faces"], 4)
            self.assertEqual(stats["triangles"], 7)  # 4 + 3
            # World X spans [-3, 3] => 6.0; Y spans [-2, 2] => 4.0; Z spans [-1, 1] => 2.0
            self.assertAlmostEqual(stats["bbox_x"], 6.0)
            self.assertAlmostEqual(stats["bbox_y"], 4.0)
            self.assertAlmostEqual(stats["bbox_z"], 2.0)
            self.assertEqual(stats["non_manifold_edges"], 1)
            self.assertEqual(stats["boundary_edges"], 2)
            self.assertEqual(stats["loose_verts"], 2)
            self.assertFalse(stats["is_watertight"])
            self.assertTrue(stats["has_uvs"])
            self.assertTrue(stats["has_vertex_colors"])
            self.assertAlmostEqual(stats["_max_dim"], 6.0)
            self.assertAlmostEqual(stats["_center"].x, 0.0)

    def test_inspect_meshes_reports_watertight_when_clean(self) -> None:
        with load_inspect_and_render() as (mod, _):
            clean = FakeMeshData(num_verts=8, polygons=[4] * 6, edges=[(True, False)] * 12, loose_verts=0)
            obj = FakeObject("Cube", clean, obj_type="MESH")
            stats = mod.inspect_meshes([obj])
            self.assertTrue(stats["is_watertight"])
            self.assertEqual(stats["triangles"], 12)

            empty_faces = FakeMeshData(num_verts=0, polygons=[], edges=[], loose_verts=0)
            empty_obj = FakeObject("EmptyMesh", empty_faces, obj_type="MESH")
            empty_stats = mod.inspect_meshes([empty_obj])
            self.assertFalse(empty_stats["is_watertight"])

    def test_normalize_for_render_parents_roots_scales_and_centers_pivot(self) -> None:
        with load_inspect_and_render() as (mod, state):
            root_empty = FakeObject("RootEmpty", None, obj_type="EMPTY")
            child1 = FakeObject("Child1", FakeMeshData(), obj_type="MESH", parent=root_empty)
            child2 = FakeObject("Child2", FakeMeshData(), obj_type="MESH", parent=root_empty)
            standalone = FakeObject("Standalone", FakeMeshData(), obj_type="MESH")

            mod.normalize_for_render([child1, child2, standalone], center=FakeVector((1.0, 2.0, 3.0)), max_dim=4.0)

            pivots = [o for o in state.created_objects if o.name == "NormalizePivot"]
            self.assertEqual(len(pivots), 1)
            pivot = pivots[0]
            self.assertIs(root_empty.parent, pivot)
            self.assertIs(standalone.parent, pivot)
            self.assertIs(child1.parent, root_empty)
            self.assertEqual(pivot.scale, (0.5, 0.5, 0.5))
            self.assertEqual(pivot.location, (0.0, 0.0, 0.0))


class TestRenderEnvironmentAndFourAngles(unittest.TestCase):
    def test_setup_render_environment_cycles(self) -> None:
        with load_inspect_and_render() as (mod, state):
            cam = mod.setup_render_environment(engine="CYCLES", resolution=256, samples=12)

            self.assertEqual(state.scene.render.engine, "CYCLES")
            self.assertEqual(state.scene.cycles.device, "CPU")
            self.assertEqual(state.scene.cycles.samples, 12)
            self.assertFalse(state.scene.cycles.use_denoising)
            self.assertEqual(state.scene.render.resolution_x, 256)
            self.assertEqual(state.scene.render.resolution_y, 256)
            self.assertEqual(state.scene.render.image_settings.file_format, "PNG")
            self.assertEqual(state.scene.render.image_settings.color_mode, "RGBA")
            self.assertEqual(len(state.created_lights), 3)
            self.assertIs(state.scene.camera, cam)
            self.assertEqual(cam.data.lens, 50.0)

    def test_setup_render_environment_eevee_next_and_fallback(self) -> None:
        with load_inspect_and_render(available_engines=("CYCLES", "BLENDER_EEVEE_NEXT")) as (mod, state):
            mod.setup_render_environment(engine="EEVEE", resolution=128, samples=8)
            self.assertEqual(state.scene.render.engine, "BLENDER_EEVEE_NEXT")

        with load_inspect_and_render(available_engines=("CYCLES", "BLENDER_EEVEE")) as (mod, state):
            mod.setup_render_environment(engine="EEVEE", resolution=128, samples=8)
            self.assertEqual(state.scene.render.engine, "BLENDER_EEVEE")

    def test_render_four_angles_stitches_quadrants_and_cleans_individuals(self) -> None:
        with load_inspect_and_render() as (mod, state), tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            cam = mod.setup_render_environment(engine="CYCLES", resolution=16, samples=4)

            grid_path = mod.render_four_angles(
                cam_obj=cam,
                stem="chair",
                out_dir=out_dir,
                distance=3.0,
                elevation_deg=30.0,
                keep_individual=False,
            )

            self.assertEqual(grid_path, out_dir / "chair_4view.png")
            self.assertTrue(grid_path.exists())
            self.assertEqual(len(state.render_calls), 4)

            # Verify camera geometry for front (0 deg) and right (90 deg)
            elev = math.radians(30.0)
            horiz = 3.0 * math.cos(elev)
            z = 3.0 * math.sin(elev)
            front_loc = state.render_calls[0]["cam_location"]
            right_loc = state.render_calls[1]["cam_location"]
            self.assertAlmostEqual(front_loc[0], 0.0, places=5)
            self.assertAlmostEqual(front_loc[1], -horiz, places=5)
            self.assertAlmostEqual(front_loc[2], z, places=5)
            self.assertAlmostEqual(right_loc[0], horiz, places=5)
            self.assertAlmostEqual(right_loc[1], 0.0, places=5)

            # Verify stitched 2x2 grid image (32x32) quadrant colors:
            # Top-left=Front (red), Top-right=Right (green), Bottom-left=Back (blue), Bottom-right=Left (yellow)
            with Image.open(grid_path) as grid_img:
                self.assertEqual(grid_img.size, (32, 32))
                arr = np.array(grid_img)
            self.assertTrue(np.array_equal(arr[4, 4], np.array([255, 0, 0, 255])))
            self.assertTrue(np.array_equal(arr[4, 20], np.array([0, 255, 0, 255])))
            self.assertTrue(np.array_equal(arr[20, 4], np.array([0, 0, 255, 255])))
            self.assertTrue(np.array_equal(arr[20, 20], np.array([255, 255, 0, 255])))

            # Individual views deleted when keep_individual=False
            for label in ("front", "right", "back", "left"):
                self.assertFalse((out_dir / f"chair_{label}.png").exists())

    def test_render_four_angles_keeps_individual_views_when_requested(self) -> None:
        with load_inspect_and_render() as (mod, _), tempfile.TemporaryDirectory() as tmpdir:
            out_dir = Path(tmpdir)
            cam = mod.setup_render_environment(engine="CYCLES", resolution=8, samples=4)
            mod.render_four_angles(
                cam_obj=cam,
                stem="vase",
                out_dir=out_dir,
                distance=3.0,
                elevation_deg=20.0,
                keep_individual=True,
            )
            for label in ("front", "right", "back", "left"):
                self.assertTrue((out_dir / f"vase_{label}.png").exists())


class TestMainWorkflow(unittest.TestCase):
    def test_main_exits_when_no_mesh_files_found(self) -> None:
        with load_inspect_and_render() as (mod, _), tempfile.TemporaryDirectory() as tmpdir:
            argv = ["blender", "--", "--input", tmpdir, "--output", str(Path(tmpdir) / "out")]
            with patch.object(sys, "argv", argv):
                with self.assertRaises(SystemExit) as ctx:
                    mod.main()
            self.assertIn("No .glb/.gltf/.obj files found", str(ctx.exception))

    def test_main_processes_meshes_skips_empty_and_writes_csv(self) -> None:
        with load_inspect_and_render() as (mod, state), tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            in_dir = root / "meshes"
            out_dir = root / "qa"
            in_dir.mkdir()
            (in_dir / "empty_scene.glb").write_bytes(b"glTF")
            (in_dir / "good_mesh.glb").write_bytes(b"glTF")

            def on_import(fmt: str, filepath: str):
                if filepath.endswith("empty_scene.glb"):
                    return []  # no mesh geometry
                return [
                    FakeObject(
                        "GoodMesh",
                        FakeMeshData(num_verts=16, polygons=[3] * 8, uv_layers=["UVMap"]),
                        obj_type="MESH",
                    )
                ]

            state.on_import = on_import
            argv = [
                "blender",
                "--",
                "--input",
                str(in_dir),
                "--output",
                str(out_dir),
                "--resolution",
                "16",
                "--samples",
                "4",
            ]
            with patch.object(sys, "argv", argv):
                mod.main()

            csv_path = out_dir / "blender_qa.csv"
            self.assertTrue(csv_path.exists())
            self.assertTrue((out_dir / "renders" / "good_mesh_4view.png").exists())
            self.assertFalse((out_dir / "renders" / "empty_scene_4view.png").exists())

            with open(csv_path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["file"], "good_mesh.glb")
            self.assertEqual(int(rows[0]["vertices"]), 16)
            self.assertEqual(int(rows[0]["triangles"]), 8)
            self.assertEqual(rows[0]["is_watertight"], "True")
            self.assertEqual(rows[0]["has_uvs"], "True")
            self.assertEqual(rows[0]["render_grid"], "good_mesh_4view.png")

    def test_main_disambiguates_nested_subdirectories(self) -> None:
        with load_inspect_and_render() as (mod, state), tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            in_dir = root / "benchmarks"
            out_dir = root / "qa"
            (in_dir / "scene_a" / "meshes").mkdir(parents=True)
            (in_dir / "scene_b" / "meshes").mkdir(parents=True)
            (in_dir / "scene_a" / "meshes" / "obj_00_mug.glb").write_bytes(b"glTF")
            (in_dir / "scene_b" / "meshes" / "obj_00_mug.glb").write_bytes(b"glTF")

            state.on_import = lambda fmt, path: [FakeObject("Mug", FakeMeshData(), obj_type="MESH")]
            argv = [
                "blender",
                "--",
                "--input",
                str(in_dir),
                "--output",
                str(out_dir),
                "--resolution",
                "8",
                "--samples",
                "2",
            ]
            with patch.object(sys, "argv", argv):
                mod.main()

            with open(out_dir / "blender_qa.csv", newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 2)
            self.assertNotEqual(rows[0]["file"], rows[1]["file"])
            self.assertNotEqual(rows[0]["render_grid"], rows[1]["render_grid"])
            self.assertTrue((out_dir / "renders" / rows[0]["render_grid"]).exists())
            self.assertTrue((out_dir / "renders" / rows[1]["render_grid"]).exists())


if __name__ == "__main__":
    unittest.main()
