"""Unit tests for script/run_benchmark.py."""

import csv
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_SCRIPT = PROJECT_ROOT / "script" / "run_benchmark.py"


def _load_run_benchmark_module():
    fake_trimesh = ModuleType("trimesh")
    fake_trimesh.load = lambda path, force="mesh": SimpleNamespace(
        vertices=[(0.0, 0.0, 0.0)] * 100,
        faces=[(0, 1, 2)] * 200,
        extents=[1.0, 1.5, 0.8],
        body_count=1,
        is_watertight=True,
    )
    saved = sys.modules.get("trimesh")
    sys.modules["trimesh"] = fake_trimesh
    try:
        spec = importlib.util.spec_from_file_location("run_benchmark_tested", BENCHMARK_SCRIPT)
        mod = importlib.util.module_from_spec(spec)
        assert spec is not None and spec.loader is not None
        spec.loader.exec_module(mod)
        return mod
    finally:
        if saved is None:
            sys.modules.pop("trimesh", None)
        else:
            sys.modules["trimesh"] = saved


class TestRunBenchmark(unittest.TestCase):
    def test_handles_mixed_missing_fail_and_multi_object_pass_without_csv_crash(self) -> None:
        mod = _load_run_benchmark_module()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_dir = root / "inputs"
            out_dir = root / "bench_out"
            input_dir.mkdir()

            # Case 1 is missing on disk; Case 2 fails in subprocess; Case 3 succeeds with 2 objects
            (input_dir / "fail_img.jpg").write_bytes(b"img")
            (input_dir / "multi_img.jpg").write_bytes(b"img")

            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "suite_name": "unit_suite",
                        "cases": [
                            {
                                "id": "01_missing",
                                "category": "missing",
                                "image": "does_not_exist.jpg",
                                "prompt": "apple.",
                                "expected_bodies": 1,
                            },
                            {
                                "id": "02_crash",
                                "category": "crash",
                                "image": "fail_img.jpg",
                                "prompt": "ghost.",
                                "expected_bodies": 1,
                            },
                            {
                                "id": "03_multi",
                                "category": "multi_object",
                                "image": "multi_img.jpg",
                                "prompt": "apple. pear.",
                                "expected_bodies": 1,
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            def fake_subprocess_run(cmd, capture_output=True, text=True):
                img_arg = Path(cmd[cmd.index("--image") + 1])
                if img_arg.name == "fail_img.jpg":
                    return SimpleNamespace(
                        returncode=1,
                        stdout="Stage 1 started\n",
                        stderr="RuntimeError: No objects detected\n",
                    )
                scene_dir = out_dir / img_arg.stem
                (scene_dir / "meshes").mkdir(parents=True, exist_ok=True)
                (scene_dir / "meshes" / "obj_00_apple.glb").write_bytes(b"glTF" + b"\x00" * 1024)
                (scene_dir / "meshes" / "obj_01_pear.glb").write_bytes(b"glTF" + b"\x00" * 2048)
                (scene_dir / "layout.json").write_text(
                    json.dumps(
                        {
                            "objects": [
                                {"id": "obj_00_apple", "mesh_glb": "meshes/obj_00_apple.glb"},
                                {"id": "obj_01_pear", "mesh_glb": "meshes/obj_01_pear.glb"},
                            ]
                        }
                    ),
                    encoding="utf-8",
                )
                return SimpleNamespace(returncode=0, stdout="ok", stderr="")

            argv = [
                "run_benchmark.py",
                "--manifest",
                str(manifest_path),
                "--input-dir",
                str(input_dir),
                "--out-dir",
                str(out_dir),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(mod.subprocess, "run", side_effect=fake_subprocess_run),
            ):
                mod.main()

            self.assertTrue((out_dir / "logs" / "02_crash_error.log").exists())
            csv_path = out_dir / "benchmark_summary.csv"
            json_path = out_dir / "benchmark_results.json"
            self.assertTrue(csv_path.exists())
            self.assertTrue(json_path.exists())

            with open(csv_path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["status"] for r in rows], ["MISSING_INPUT", "FAIL", "PASS"])
            self.assertEqual(int(rows[2]["object_count"]), 2)
            self.assertEqual(int(rows[2]["faces"]), 400)
            # 2 objects with 1 body each -> total bodies = 2 <= max(1, 2) -> not fragmented
            self.assertEqual(rows[2]["fragmented"], "False")
            self.assertEqual(rows[2]["is_watertight"], "True")

    def test_skip_existing_reuses_completed_scene(self) -> None:
        mod = _load_run_benchmark_module()

        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            input_dir = root / "inputs"
            out_dir = root / "bench_out"
            input_dir.mkdir()
            (input_dir / "glasses.jpg").write_bytes(b"img")

            scene_dir = out_dir / "glasses"
            (scene_dir / "meshes").mkdir(parents=True)
            (scene_dir / "meshes" / "obj_00_glasses.glb").write_bytes(b"glTF")
            (scene_dir / "layout.json").write_text(
                json.dumps({"objects": [{"id": "obj_00_glasses", "mesh_glb": "meshes/obj_00_glasses.glb"}]}),
                encoding="utf-8",
            )

            manifest_path = root / "manifest.json"
            manifest_path.write_text(
                json.dumps(
                    {
                        "suite_name": "skip_suite",
                        "cases": [
                            {
                                "id": "03_thin_eyeglasses",
                                "category": "thin_hollow",
                                "image": "glasses.jpg",
                                "prompt": "eyeglasses.",
                                "expected_bodies": 1,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            argv = [
                "run_benchmark.py",
                "--manifest",
                str(manifest_path),
                "--input-dir",
                str(input_dir),
                "--out-dir",
                str(out_dir),
                "--skip-existing",
            ]
            with (
                patch.object(sys, "argv", argv),
                patch.object(mod.subprocess, "run") as mock_run,
            ):
                mod.main()

            mock_run.assert_not_called()
            report = json.loads((out_dir / "benchmark_results.json").read_text(encoding="utf-8"))
            self.assertEqual(report["results"][0]["status"], "SKIPPED_EXISTS")


if __name__ == "__main__":
    unittest.main()
