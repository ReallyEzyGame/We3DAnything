import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="We3DAnything v2.0: Prompt-Guided Image-to-3D (Hunyuan3D-2)")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--hunyuan-dir", type=Path, default=Path("/content/Hunyuan3D-2"))
    parser.add_argument("--model-id", type=str, default="tencent/Hunyuan3D-2")
    parser.add_argument("--subfolder", type=str, default=None)
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--octree-resolution", type=int, default=256)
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

    cutout_rgba = cutouts_dir / f"{args.image.stem}_cutout_rgba.png"
    out_glb = meshes_dir / f"{args.image.stem}.glb"

    # Stage 2: Fresh GPU process for Hunyuan3D-2 (zero leftover VRAM from Stage 1)
    stage2_cmd = [
        sys.executable,
        str(src_dir / "stage2_hunyuan3d.py"),
        "--input", str(cutout_rgba),
        "--output", str(out_glb),
        "--hunyuan-dir", str(args.hunyuan_dir),
        "--model-id", args.model_id,
        "--steps", str(args.steps),
        "--octree-resolution", str(args.octree_resolution),
        "--metrics-csv", str(metrics_csv),
    ]
    if args.subfolder:
        stage2_cmd.extend(["--subfolder", args.subfolder])

    subprocess.run(stage2_cmd, check=True)
    print(f"\nPipeline complete! Open this file in Blender:\n  {out_glb}")


if __name__ == "__main__":
    main()