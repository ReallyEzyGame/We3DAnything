import argparse
import subprocess
import sys
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description="We3DAnything v3.0: Split-and-Assemble Multi-Object Pipeline")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--hunyuan-dir", type=Path, default=Path("/content/Hunyuan3D-2"))
    parser.add_argument("--model-id", type=str, default="tencent/Hunyuan3D-2")
    parser.add_argument("--subfolder", type=str, default=None)
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.60)
    parser.add_argument("--max-objects", type=int, default=8)
    parser.add_argument("--foreground-ratio", type=float, default=0.85)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--octree-resolution", type=int, default=256)
    parser.add_argument("--num-chunks", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    src_dir = Path(__file__).resolve().parent
    scene_dir = args.out_dir / args.image.stem
    layout_path = scene_dir / "layout.json"

    # Stage 1: Per-instance cutouts + Depth Anything V2 layout.json
    subprocess.run(
        [
            sys.executable,
            str(src_dir / "stage1_extract.py"),
            "--image", str(args.image),
            "--prompt", args.prompt,
            "--out-dir", str(scene_dir),
            "--box-threshold", str(args.box_threshold),
            "--text-threshold", str(args.text_threshold),
            "--iou-threshold", str(args.iou_threshold),
            "--max-objects", str(args.max_objects),
            "--foreground-ratio", str(args.foreground_ratio),
        ],
        check=True,
    )

    # Stage 2: Fresh GPU process for batch Hunyuan3D-2
    stage2_cmd = [
        sys.executable,
        str(src_dir / "stage2_3d_modeling.py"),
        "--layout", str(layout_path),
        "--hunyuan-dir", str(args.hunyuan_dir),
        "--model-id", args.model_id,
        "--steps", str(args.steps),
        "--octree-resolution", str(args.octree_resolution),
        "--num-chunks", str(args.num_chunks),
        "--seed", str(args.seed),
    ]
    if args.subfolder:
        stage2_cmd.extend(["--subfolder", args.subfolder])

    subprocess.run(stage2_cmd, check=True)
    print(f"\nScene artifacts ready for Blender assembly:\n  {scene_dir}")


if __name__ == "__main__":
    main()
