import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from PIL import Image


def run_hunyuan3d(
    cutout_rgba_path: Path,
    out_glb: Path,
    hunyuan_dir: Path,
    model_id: str = "tencent/Hunyuan3D-2",
    subfolder: str | None = None,
    steps: int = 30,
    octree_resolution: int = 256,
    num_chunks: int = 20000,
    seed: int = 42,
    metrics_csv: Path | None = None,
) -> Path:
    sys.path.insert(0, str(hunyuan_dir))
    from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_glb.parent.mkdir(parents=True, exist_ok=True)

    print(
        f"[Stage 2 - Hunyuan3D] Loading {model_id} "
        f"(subfolder={subfolder}, steps={steps}, octree={octree_resolution}) on {device}..."
    )
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    load_kwargs = {"device": device, "dtype": torch.float16 if device == "cuda" else torch.float32}
    if subfolder:
        load_kwargs["subfolder"] = subfolder
    if "2mini" in model_id:
        load_kwargs["variant"] = "fp16"

    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_id, **load_kwargs)

    # Hunyuan3D-2 expects an RGBA image with transparent background
    img = Image.open(cutout_rgba_path).convert("RGBA")
    generator = torch.Generator(device=device).manual_seed(seed)

    with torch.no_grad():
        mesh = pipeline(
            image=img,
            num_inference_steps=steps,
            octree_resolution=octree_resolution,
            num_chunks=num_chunks,
            generator=generator,
            output_type="trimesh",
        )[0]

    mesh.export(out_glb)

    elapsed = time.perf_counter() - t0
    peak_vram_gb = (
        torch.cuda.max_memory_allocated() / (1024**3) if device == "cuda" else 0.0
    )
    file_mb = out_glb.stat().st_size / (1024**2)

    print(
        f"[Stage 2 - Hunyuan3D] Exported {out_glb.name} | {elapsed:.2f}s | "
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
                    "cutout": cutout_rgba_path.name,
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
    parser = argparse.ArgumentParser(description="Stage 2: Cutout RGBA PNG -> Hunyuan3D-2 .glb (Shape)")
    parser.add_argument("--input", type=Path, required=True, help="Path to *_cutout_rgba.png from Stage 1.")
    parser.add_argument("--output", type=Path, required=True, help="Destination .glb path.")
    parser.add_argument("--hunyuan-dir", type=Path, default=Path("/content/Hunyuan3D-2"))
    parser.add_argument(
        "--model-id",
        type=str,
        default="tencent/Hunyuan3D-2",
        help="Hugging Face repo ID (e.g. 'tencent/Hunyuan3D-2' or 'tencent/Hunyuan3D-2mini').",
    )
    parser.add_argument(
        "--subfolder",
        type=str,
        default=None,
        help="Optional HF subfolder (e.g. 'hunyuan3d-dit-v2-mini' for 2mini).",
    )
    parser.add_argument("--steps", type=int, default=30, help="Diffusion steps (30 is a good quality/speed balance).")
    parser.add_argument("--octree-resolution", type=int, default=256, help="Marching cubes octree grid resolution.")
    parser.add_argument("--num-chunks", type=int, default=20000, help="Lower to 8000 if you hit CUDA OOM.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metrics-csv", type=Path, default=None)
    args = parser.parse_args()

    run_hunyuan3d(
        cutout_rgba_path=args.input,
        out_glb=args.output,
        hunyuan_dir=args.hunyuan_dir,
        model_id=args.model_id,
        subfolder=args.subfolder,
        steps=args.steps,
        octree_resolution=args.octree_resolution,
        num_chunks=args.num_chunks,
        seed=args.seed,
        metrics_csv=args.metrics_csv,
    )