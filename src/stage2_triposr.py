import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np
import torch
import trimesh
from PIL import Image


def align_triposr_to_gltf(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Convert TripoSR coordinates (Z-up, +X front) to glTF 2.0 (Y-up, +Z front).

    When Blender imports the resulting .glb, the object lands upright (+Z up)
    and facing the standard Front camera (-Y).
    """
    rot_x = trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0])
    rot_y = trimesh.transformations.rotation_matrix(-np.pi / 2, [0, 1, 0])
    mesh.apply_transform(rot_y @ rot_x)
    return mesh


def run_triposr(
    cutout_path: Path,
    out_glb: Path,
    triposr_dir: Path,
    chunk_size: int = 8192,
    mc_resolution: int = 256,
    align_gltf: bool = True,
    metrics_csv: Path | None = None,
) -> Path:
    sys.path.insert(0, str(triposr_dir))
    from tsr.system import TSR

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    out_glb.parent.mkdir(parents=True, exist_ok=True)

    print(f"[Stage 2] Loading TripoSR on {device} (chunk_size={chunk_size}, mc_res={mc_resolution})...")
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    model = TSR.from_pretrained(
        "stabilityai/TripoSR",
        config_name="config.yaml",
        weight_name="model.ckpt",
    )
    model.renderer.set_chunk_size(chunk_size)
    model.to(device)

    img = Image.open(cutout_path).convert("RGB")
    with torch.no_grad():
        scene_codes = model([img], device=device)

    mesh = model.extract_mesh(
        scene_codes,
        has_vertex_color=True,
        resolution=mc_resolution,
    )[0]

    if align_gltf:
        mesh = align_triposr_to_gltf(mesh)

    mesh.export(out_glb)

    elapsed = time.perf_counter() - t0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024**3) if device.startswith("cuda") else 0.0
    )
    file_mb = out_glb.stat().st_size / (1024**2)

    print(
        f"[Stage 2] Exported {out_glb.name} | {elapsed:.2f}s | "
        f"Peak VRAM: {peak_vram_gb:.2f} GB | "
        f"{len(mesh.vertices):,} verts / {len(mesh.faces):,} faces | {file_mb:.2f} MB"
    )

    if metrics_csv is not None:
        metrics_csv.parent.mkdir(parents=True, exist_ok=True)
        write_header = not metrics_csv.exists()
        with open(metrics_csv, "a", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "cutout",
                    "output_glb",
                    "runtime_sec",
                    "peak_vram_gb",
                    "vertices",
                    "faces",
                    "file_size_mb",
                ],
            )
            if write_header:
                writer.writeheader()
            writer.writerow(
                {
                    "cutout": cutout_path.name,
                    "output_glb": out_glb.name,
                    "runtime_sec": round(elapsed, 3),
                    "peak_vram_gb": round(peak_vram_gb, 3),
                    "vertices": len(mesh.vertices),
                    "faces": len(mesh.faces),
                    "file_size_mb": round(file_mb, 3),
                }
            )

    return out_glb


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2: Cutout PNG -> TripoSR .glb")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--triposr-dir", type=Path, default=Path("/content/TripoSR"))
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--mc-resolution", type=int, default=256)
    parser.add_argument("--no-align", action="store_true", help="Skip glTF Y-up/+Z-front axis alignment.")
    parser.add_argument("--metrics-csv", type=Path, default=None)
    args = parser.parse_args()

    run_triposr(
        cutout_path=args.input,
        out_glb=args.output,
        triposr_dir=args.triposr_dir,
        chunk_size=args.chunk_size,
        mc_resolution=args.mc_resolution,
        align_gltf=not args.no_align,
        metrics_csv=args.metrics_csv,
    )