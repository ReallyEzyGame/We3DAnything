"""Unit tests for src/run_pipeline.py."""

import io
import subprocess
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import run_pipeline


class TestRunPipeline(unittest.TestCase):
    def test_invokes_stage1_and_stage2_with_default_args(self) -> None:
        argv = [
            "run_pipeline.py",
            "--image",
            "/tmp/inputs/lamp.png",
            "--prompt",
            "table lamp",
            "--out-dir",
            "/tmp/outputs",
        ]
        stdout = io.StringIO()
        with (
            patch.object(sys, "argv", argv),
            patch.object(run_pipeline.subprocess, "run") as mock_run,
            redirect_stdout(stdout),
        ):
            run_pipeline.main()

        self.assertEqual(mock_run.call_count, 2)

        stage1_cmd = mock_run.call_args_list[0].args[0]
        stage1_kwargs = mock_run.call_args_list[0].kwargs
        self.assertEqual(
            stage1_cmd,
            [
                sys.executable,
                str(SRC_DIR / "stage1_extract.py"),
                "--image",
                "/tmp/inputs/lamp.png",
                "--prompt",
                "table lamp",
                "--out-dir",
                "/tmp/outputs/cutouts",
                "--box-threshold",
                "0.25",
            ],
        )
        self.assertTrue(stage1_kwargs.get("check"))

        stage2_cmd = mock_run.call_args_list[1].args[0]
        stage2_kwargs = mock_run.call_args_list[1].kwargs
        self.assertEqual(
            stage2_cmd,
            [
                sys.executable,
                str(SRC_DIR / "stage2_triposr.py"),
                "--input",
                "/tmp/outputs/cutouts/lamp_cutout_gray.png",
                "--output",
                "/tmp/outputs/meshes/lamp.glb",
                "--triposr-dir",
                "/content/TripoSR",
                "--chunk-size",
                "8192",
                "--mc-resolution",
                "256",
                "--metrics-csv",
                "/tmp/outputs/metrics.csv",
            ],
        )
        self.assertTrue(stage2_kwargs.get("check"))
        self.assertIn("/tmp/outputs/meshes/lamp.glb", stdout.getvalue())

    def test_forwards_custom_flags(self) -> None:
        argv = [
            "run_pipeline.py",
            "--image",
            "/data/chair.jpg",
            "--prompt",
            "chair. cushion.",
            "--out-dir",
            "/data/out",
            "--triposr-dir",
            "/opt/TripoSR",
            "--box-threshold",
            "0.18",
            "--chunk-size",
            "4096",
            "--mc-resolution",
            "128",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(run_pipeline.subprocess, "run") as mock_run,
        ):
            run_pipeline.main()

        stage1_cmd = mock_run.call_args_list[0].args[0]
        stage2_cmd = mock_run.call_args_list[1].args[0]

        self.assertEqual(stage1_cmd[stage1_cmd.index("--box-threshold") + 1], "0.18")
        self.assertEqual(stage2_cmd[stage2_cmd.index("--triposr-dir") + 1], "/opt/TripoSR")
        self.assertEqual(stage2_cmd[stage2_cmd.index("--chunk-size") + 1], "4096")
        self.assertEqual(stage2_cmd[stage2_cmd.index("--mc-resolution") + 1], "128")
        self.assertEqual(
            stage2_cmd[stage2_cmd.index("--input") + 1],
            "/data/out/cutouts/chair_cutout_gray.png",
        )
        self.assertEqual(
            stage2_cmd[stage2_cmd.index("--output") + 1],
            "/data/out/meshes/chair.glb",
        )

    def test_stage1_failure_aborts_before_stage2(self) -> None:
        argv = [
            "run_pipeline.py",
            "--image",
            "/tmp/a.png",
            "--prompt",
            "chair",
            "--out-dir",
            "/tmp/out",
        ]
        err = subprocess.CalledProcessError(returncode=1, cmd="stage1_extract.py")
        with (
            patch.object(sys, "argv", argv),
            patch.object(run_pipeline.subprocess, "run", side_effect=err) as mock_run,
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                run_pipeline.main()

        self.assertEqual(mock_run.call_count, 1)

    def test_stage2_failure_propagates(self) -> None:
        argv = [
            "run_pipeline.py",
            "--image",
            "/tmp/a.png",
            "--prompt",
            "chair",
            "--out-dir",
            "/tmp/out",
        ]
        err = subprocess.CalledProcessError(returncode=2, cmd="stage2_triposr.py")
        with (
            patch.object(sys, "argv", argv),
            patch.object(run_pipeline.subprocess, "run", side_effect=[None, err]) as mock_run,
        ):
            with self.assertRaises(subprocess.CalledProcessError):
                run_pipeline.main()

        self.assertEqual(mock_run.call_count, 2)

    def test_missing_required_args_exits(self) -> None:
        with (
            patch.object(sys, "argv", ["run_pipeline.py", "--image", "/tmp/a.png"]),
            patch("sys.stderr", new_callable=io.StringIO),
        ):
            with self.assertRaises(SystemExit) as ctx:
                run_pipeline.main()
        self.assertNotEqual(ctx.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
