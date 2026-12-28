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
    def test_invokes_stage1_and_stage2_as_isolated_subprocesses_with_defaults(self) -> None:
        argv = [
            "run_pipeline.py",
            "--image",
            "/tmp/inputs/lamp.png",
            "--prompt",
            "table lamp.",
            "--out-dir",
            "/tmp/outputs/scenes",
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
                "table lamp.",
                "--out-dir",
                "/tmp/outputs/scenes/lamp",
                "--box-threshold",
                "0.25",
                "--text-threshold",
                "0.25",
                "--iou-threshold",
                "0.6",
                "--max-objects",
                "8",
                "--foreground-ratio",
                "0.85",
            ],
        )
        self.assertTrue(stage1_kwargs.get("check"))

        stage2_cmd = mock_run.call_args_list[1].args[0]
        stage2_kwargs = mock_run.call_args_list[1].kwargs
        self.assertEqual(
            stage2_cmd,
            [
                sys.executable,
                str(SRC_DIR / "stage2_3d_modeling.py"),
                "--layout",
                "/tmp/outputs/scenes/lamp/layout.json",
                "--hunyuan-dir",
                "/content/Hunyuan3D-2",
                "--model-id",
                "tencent/Hunyuan3D-2",
                "--steps",
                "30",
                "--octree-resolution",
                "256",
                "--num-chunks",
                "20000",
                "--seed",
                "42",
            ],
        )
        self.assertTrue(stage2_kwargs.get("check"))
        self.assertIn("/tmp/outputs/scenes/lamp", stdout.getvalue())

    def test_forwards_custom_flags_and_optional_subfolder(self) -> None:
        argv = [
            "run_pipeline.py",
            "--image",
            "/data/chair.jpg",
            "--prompt",
            "chair. cushion.",
            "--out-dir",
            "/data/out",
            "--hunyuan-dir",
            "/opt/Hunyuan3D-2",
            "--model-id",
            "tencent/Hunyuan3D-2mini",
            "--subfolder",
            "hunyuan3d-dit-v2-mini",
            "--box-threshold",
            "0.18",
            "--max-objects",
            "4",
            "--steps",
            "20",
            "--octree-resolution",
            "384",
            "--num-chunks",
            "8000",
        ]
        with (
            patch.object(sys, "argv", argv),
            patch.object(run_pipeline.subprocess, "run") as mock_run,
        ):
            run_pipeline.main()

        stage1_cmd = mock_run.call_args_list[0].args[0]
        stage2_cmd = mock_run.call_args_list[1].args[0]

        self.assertEqual(stage1_cmd[stage1_cmd.index("--box-threshold") + 1], "0.18")
        self.assertEqual(stage1_cmd[stage1_cmd.index("--max-objects") + 1], "4")
        self.assertEqual(stage2_cmd[stage2_cmd.index("--hunyuan-dir") + 1], "/opt/Hunyuan3D-2")
        self.assertEqual(stage2_cmd[stage2_cmd.index("--model-id") + 1], "tencent/Hunyuan3D-2mini")
        self.assertEqual(stage2_cmd[stage2_cmd.index("--subfolder") + 1], "hunyuan3d-dit-v2-mini")
        self.assertEqual(stage2_cmd[stage2_cmd.index("--octree-resolution") + 1], "384")
        self.assertEqual(stage2_cmd[stage2_cmd.index("--num-chunks") + 1], "8000")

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
