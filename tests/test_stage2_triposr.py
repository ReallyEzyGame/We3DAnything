"""Unit tests for src/stage2_triposr.py."""

import csv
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

import stage2_triposr


def _write_fake_triposr_repo(triposr_dir: Path, glb_payload: bytes = b"glTF_FAKE_MESH_DATA") -> None:
    """Create a minimal fake TripoSR repo with tsr.system.TSR that records all calls."""
    tsr_pkg = triposr_dir / "tsr"
    tsr_pkg.mkdir(parents=True, exist_ok=True)
    (tsr_pkg / "__init__.py").write_text("", encoding="utf-8")
    (tsr_pkg / "system.py").write_text(
        textwrap.dedent(
            f"""
            from pathlib import Path

            PAYLOAD = {glb_payload!r}


            class FakeMesh:
                def __init__(self, num_verts=120, num_faces=240):
                    self.vertices = [(0.0, 0.0, 0.0)] * num_verts
                    self.faces = [(0, 1, 2)] * num_faces
                    self.exported_paths = []

                def export(self, out_path):
                    Path(out_path).write_bytes(PAYLOAD)
                    self.exported_paths.append(Path(out_path))


            class FakeRenderer:
                def __init__(self):
                    self.chunk_size = None

                def set_chunk_size(self, chunk_size):
                    self.chunk_size = chunk_size


            class TSR:
                last_instance = None

                def __init__(self, pretrained_args):
                    self.pretrained_args = pretrained_args
                    self.renderer = FakeRenderer()
                    self.device = None
                    self.call_inputs = None
                    self.extract_kwargs = None
                    self.mesh = FakeMesh()

                @classmethod
                def from_pretrained(cls, model_id, config_name, weight_name):
                    inst = cls((model_id, config_name, weight_name))
                    cls.last_instance = inst
                    return inst

                def to(self, device):
                    self.device = device
                    return self

                def __call__(self, images, device):
                    self.call_inputs = (images, device)
                    return ["fake_scene_code"]

                def extract_mesh(self, scene_codes, has_vertex_color, resolution):
                    self.extract_kwargs = {{
                        "scene_codes": scene_codes,
                        "has_vertex_color": has_vertex_color,
                        "resolution": resolution,
                    }}
                    return [self.mesh]
            """
        ),
        encoding="utf-8",
    )


class TestRunTriposr(unittest.TestCase):
    def setUp(self) -> None:
        self._orig_sys_path = list(sys.path)
        self._orig_tsr_modules = {
            k: v for k, v in sys.modules.items() if k == "tsr" or k.startswith("tsr.")
        }

    def tearDown(self) -> None:
        sys.path[:] = self._orig_sys_path
        for key in list(sys.modules.keys()):
            if key == "tsr" or key.startswith("tsr."):
                del sys.modules[key]
        sys.modules.update(self._orig_tsr_modules)

    def _clear_tsr_modules(self) -> None:
        for key in list(sys.modules.keys()):
            if key == "tsr" or key.startswith("tsr."):
                del sys.modules[key]

    def test_cpu_execution_exports_glb_and_writes_metrics_csv(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            triposr_dir = tmp / "TripoSR"
            payload = b"glTF" + b"\x00" * 2044  # 2048 bytes
            _write_fake_triposr_repo(triposr_dir, glb_payload=payload)
            self._clear_tsr_modules()

            cutout_path = tmp / "sample_cutout_gray.png"
            Image.new("RGB", (64, 64), color=(127, 127, 127)).save(cutout_path)
            out_glb = tmp / "meshes" / "sample.glb"
            metrics_csv = tmp / "reports" / "metrics.csv"

            with (
                patch.object(stage2_triposr.torch.cuda, "is_available", return_value=False),
                patch.object(stage2_triposr.torch.cuda, "reset_peak_memory_stats") as mock_reset,
            ):
                returned = stage2_triposr.run_triposr(
                    cutout_path=cutout_path,
                    out_glb=out_glb,
                    triposr_dir=triposr_dir,
                    chunk_size=4096,
                    mc_resolution=128,
                    metrics_csv=metrics_csv,
                )

            self.assertEqual(returned, out_glb)
            self.assertTrue(out_glb.exists())
            self.assertEqual(out_glb.read_bytes(), payload)
            mock_reset.assert_not_called()

            from tsr.system import TSR

            inst = TSR.last_instance
            self.assertEqual(
                inst.pretrained_args,
                ("stabilityai/TripoSR", "config.yaml", "model.ckpt"),
            )
            self.assertEqual(inst.renderer.chunk_size, 4096)
            self.assertEqual(inst.device, "cpu")
            self.assertEqual(len(inst.call_inputs[0]), 1)
            self.assertEqual(inst.call_inputs[0][0].mode, "RGB")
            self.assertEqual(inst.call_inputs[1], "cpu")
            self.assertEqual(
                inst.extract_kwargs,
                {
                    "scene_codes": ["fake_scene_code"],
                    "has_vertex_color": True,
                    "resolution": 128,
                },
            )

            self.assertTrue(metrics_csv.exists())
            with open(metrics_csv, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 1)
            row = rows[0]
            self.assertEqual(row["cutout"], "sample_cutout_gray.png")
            self.assertEqual(row["output_glb"], "sample.glb")
            self.assertEqual(float(row["peak_vram_gb"]), 0.0)
            self.assertEqual(int(row["vertices"]), 120)
            self.assertEqual(int(row["faces"]), 240)
            self.assertAlmostEqual(float(row["file_size_mb"]), round(2048 / (1024**2), 3))

    def test_cuda_execution_records_peak_vram_and_appends_csv_without_duplicate_header(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            triposr_dir = tmp / "TripoSR"
            _write_fake_triposr_repo(triposr_dir)
            self._clear_tsr_modules()

            cutout1 = tmp / "first_cutout_gray.png"
            cutout2 = tmp / "second_cutout_gray.png"
            Image.new("RGB", (32, 32), color=(100, 100, 100)).save(cutout1)
            Image.new("RGB", (32, 32), color=(150, 150, 150)).save(cutout2)
            metrics_csv = tmp / "metrics.csv"

            two_gb = 2 * (1024**3)
            with (
                patch.object(stage2_triposr.torch.cuda, "is_available", return_value=True),
                patch.object(stage2_triposr.torch.cuda, "reset_peak_memory_stats") as mock_reset,
                patch.object(stage2_triposr.torch.cuda, "max_memory_allocated", return_value=two_gb),
            ):
                stage2_triposr.run_triposr(
                    cutout_path=cutout1,
                    out_glb=tmp / "m1.glb",
                    triposr_dir=triposr_dir,
                    metrics_csv=metrics_csv,
                )
                stage2_triposr.run_triposr(
                    cutout_path=cutout2,
                    out_glb=tmp / "m2.glb",
                    triposr_dir=triposr_dir,
                    metrics_csv=metrics_csv,
                )

            self.assertEqual(mock_reset.call_count, 2)
            from tsr.system import TSR

            self.assertEqual(TSR.last_instance.device, "cuda:0")

            lines = metrics_csv.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 3)  # 1 header + 2 rows
            with open(metrics_csv, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual([r["output_glb"] for r in rows], ["m1.glb", "m2.glb"])
            self.assertTrue(all(float(r["peak_vram_gb"]) == 2.0 for r in rows))

    def test_no_metrics_csv_when_none(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            triposr_dir = tmp / "TripoSR"
            _write_fake_triposr_repo(triposr_dir)
            self._clear_tsr_modules()

            cutout = tmp / "only_mesh.png"
            Image.new("RGB", (16, 16), color=(127, 127, 127)).save(cutout)
            out_glb = tmp / "only_mesh.glb"

            with patch.object(stage2_triposr.torch.cuda, "is_available", return_value=False):
                stage2_triposr.run_triposr(
                    cutout_path=cutout,
                    out_glb=out_glb,
                    triposr_dir=triposr_dir,
                    metrics_csv=None,
                )

            self.assertTrue(out_glb.exists())
            self.assertEqual(list(tmp.glob("*.csv")), [])

    def test_cli_entrypoint(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            triposr_dir = tmp / "TripoSR"
            _write_fake_triposr_repo(triposr_dir)
            self._clear_tsr_modules()

            cutout = tmp / "cli_cutout.png"
            Image.new("RGB", (32, 32), color=(127, 127, 127)).save(cutout)
            out_glb = tmp / "cli.glb"
            metrics_csv = tmp / "cli_metrics.csv"

            argv = [
                str(SRC_DIR / "stage2_triposr.py"),
                "--input",
                str(cutout),
                "--output",
                str(out_glb),
                "--triposr-dir",
                str(triposr_dir),
                "--chunk-size",
                "2048",
                "--mc-resolution",
                "64",
                "--metrics-csv",
                str(metrics_csv),
            ]
            with (
                patch.object(sys, "argv", argv),
                patch("torch.cuda.is_available", return_value=False),
            ):
                runpy.run_path(str(SRC_DIR / "stage2_triposr.py"), run_name="__main__")

            self.assertTrue(out_glb.exists())
            self.assertTrue(metrics_csv.exists())


if __name__ == "__main__":
    unittest.main()
