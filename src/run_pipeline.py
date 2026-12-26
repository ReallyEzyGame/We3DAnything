import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="We3DAnything: Prompt-Guided Image-to-3D Pipeline")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--triposr-dir", type=Path, default=Path("/content/TripoSR"))
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--chunk-size", type=int, default=8192)
    parser.add_argument("--mc-resolution", type=int, default=256)
    args = parser.parse_args()

    src_dir = Path(__file__).resolve().parent
    cutouts_dir = args.out_dir / "cutouts"
    meshes_dir = args.out_dir / "meshes"
    metrics_csv = args.out_dir / "metrics.csv"

    # Stage 1: Isolated GPU process for Grounding DINO + SAM
    subprocess.run(
        [
            sys.executable,
            str(src_dir / "stage1_extract.py"),
            "--image", str(args.image),
            "--prompt", args.prompt,
            "--out-dir", str(cutouts_dir),
            "--box-threshold", str(args.box_threshold),
        ],
        check=True,
    )

    cutout_gray = cutouts_dir / f"{args.image.stem}_cutout_gray.png"
    out_glb = meshes_dir / f"{args.image.stem}.glb"

    # Stage 2: Fresh GPU process for TripoSR (zero leftover VRAM from Stage 1)
    subprocess.run(
        [
            sys.executable,
            str(src_dir / "stage2_triposr.py"),
            "--input", str(cutout_gray),
            "--output", str(out_glb),
            "--triposr-dir", str(args.triposr_dir),
            "--chunk-size", str(args.chunk_size),
            "--mc-resolution", str(args.mc_resolution),
            "--metrics-csv", str(metrics_csv),
        ],
        check=True,
    )

    print(f"\nPipeline complete! Open this file in Blender:\n  {out_glb}")


if __name__ == "__main__":
    main()

    