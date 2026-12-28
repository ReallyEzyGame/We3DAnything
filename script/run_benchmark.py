"""
Automated benchmark runner for We3DAnything.

Runs every test case in benchmarks/manifest.json through src/run_pipeline.py,
catches per-case failures, checks per-instance mesh integrity with trimesh, and
saves benchmark_summary.csv + benchmark_results.json.

Usage (Colab):
    python script/run_benchmark.py \
        --manifest benchmarks/manifest.json \
        --input-dir /content/drive/MyDrive/We3DAnything/input_images \
        --out-dir /content/drive/MyDrive/We3DAnything/benchmarks/v3.0 \
        --skip-existing
"""

import argparse
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

import trimesh


REPO_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_SCRIPT = REPO_ROOT / "src" / "run_pipeline.py"

FIELDNAMES = [
    "id",
    "category",
    "image",
    "prompt",
    "status",
    "runtime_sec",
    "object_count",
    "vertices",
    "faces",
    "body_count",
    "expected_bodies",
    "fragmented",
    "is_watertight",
    "bbox_x",
    "bbox_y",
    "bbox_z",
    "file_size_mb",
    "error",
]


def inspect_glb_quick(glb_path: Path) -> dict:
    """Fast topology check on an exported .glb without needing Blender."""
    mesh = trimesh.load(glb_path, force="mesh")
    num_verts = int(len(mesh.vertices)) if hasattr(mesh, "vertices") else 0
    num_faces = int(len(mesh.faces)) if hasattr(mesh, "faces") else 0
    extents = mesh.extents if (num_verts > 0 and mesh.extents is not None) else [0.0, 0.0, 0.0]
    body_count = int(mesh.body_count) if num_faces > 0 else 0
    watertight = bool(num_faces > 0 and mesh.is_watertight)

    return {
        "vertices": num_verts,
        "faces": num_faces,
        "body_count": body_count,
        "is_watertight": watertight,
        "bbox_x": round(float(extents[0]), 4),
        "bbox_y": round(float(extents[1]), 4),
        "bbox_z": round(float(extents[2]), 4),
        "file_size_mb": round(glb_path.stat().st_size / (1024**2), 3),
    }


def inspect_scene_outputs(scene_dir: Path, expected_bodies: int = 1) -> dict:
    """Inspect layout.json and aggregate topology metrics across all instance .glb files."""
    layout_path = scene_dir / "layout.json"
    if not layout_path.is_file():
        raise FileNotFoundError(f"layout.json was not created in {scene_dir}")

    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    objects = layout.get("objects", [])
    if not objects:
        raise ValueError(f"layout.json in {scene_dir} contains 0 objects")

    per_obj_stats = []
    for obj in objects:
        glb_path = scene_dir / obj["mesh_glb"]
        if not glb_path.is_file():
            raise FileNotFoundError(f"Missing expected mesh: {glb_path.relative_to(scene_dir)}")
        per_obj_stats.append(inspect_glb_quick(glb_path))

    total_bodies = sum(s["body_count"] for s in per_obj_stats)
    allowed_bodies = max(expected_bodies, len(per_obj_stats))

    return {
        "object_count": len(per_obj_stats),
        "vertices": sum(s["vertices"] for s in per_obj_stats),
        "faces": sum(s["faces"] for s in per_obj_stats),
        "body_count": total_bodies,
        "fragmented": total_bodies > allowed_bodies,
        "is_watertight": all(s["is_watertight"] for s in per_obj_stats),
        "bbox_x": round(max(s["bbox_x"] for s in per_obj_stats), 4),
        "bbox_y": round(max(s["bbox_y"] for s in per_obj_stats), 4),
        "bbox_z": round(max(s["bbox_z"] for s in per_obj_stats), 4),
        "file_size_mb": round(sum(s["file_size_mb"] for s in per_obj_stats), 3),
    }


def run_case(
    case: dict,
    input_dir: Path,
    out_dir: Path,
    args: argparse.Namespace,
) -> dict:
    case_id = case["id"]
    image_path = input_dir / case["image"]
    scene_dir = out_dir / image_path.stem
    layout_path = scene_dir / "layout.json"
    expected_bodies = int(case.get("expected_bodies", 1))

    base_row = {
        "id": case_id,
        "category": case["category"],
        "image": case["image"],
        "prompt": case["prompt"],
        "status": "FAIL",
        "runtime_sec": 0.0,
        "object_count": 0,
        "vertices": 0,
        "faces": 0,
        "body_count": 0,
        "expected_bodies": expected_bodies,
        "fragmented": False,
        "is_watertight": False,
        "bbox_x": 0.0,
        "bbox_y": 0.0,
        "bbox_z": 0.0,
        "file_size_mb": 0.0,
        "error": "",
    }

    if not image_path.is_file():
        base_row["status"] = "MISSING_INPUT"
        base_row["error"] = f"File not found: {image_path}"
        return base_row

    # Resume cleanly after a Colab timeout if scene layout and all instance GLBs exist
    if args.skip_existing and layout_path.is_file():
        try:
            stats = inspect_scene_outputs(scene_dir, expected_bodies=expected_bodies)
            base_row.update(stats)
            base_row["status"] = "SKIPPED_EXISTS"
            return base_row
        except Exception as exc:
            base_row["error"] = f"Existing scene incomplete ({exc}); re-running."

    cmd = [
        sys.executable,
        str(PIPELINE_SCRIPT),
        "--image", str(image_path),
        "--prompt", case["prompt"],
        "--out-dir", str(out_dir),
        "--hunyuan-dir", str(args.hunyuan_dir),
        "--model-id", args.model_id,
        "--box-threshold", str(case.get("box_threshold", 0.25)),
        "--iou-threshold", str(case.get("iou_threshold", args.iou_threshold)),
        "--max-objects", str(case.get("max_objects", args.max_objects)),
        "--steps", str(args.steps),
        "--octree-resolution", str(args.octree_resolution),
        "--num-chunks", str(args.num_chunks),
    ]
    if args.subfolder:
        cmd.extend(["--subfolder", args.subfolder])

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.perf_counter() - t0
    base_row["runtime_sec"] = round(elapsed, 2)

    if proc.returncode != 0:
        err_lines = [ln.strip() for ln in proc.stderr.splitlines() if ln.strip()]
        base_row["error"] = err_lines[-1] if err_lines else f"Exit code {proc.returncode}"
        # Save full traceback per failed case for debugging
        log_dir = out_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        (log_dir / f"{case_id}_error.log").write_text(
            f"STDOUT:\n{proc.stdout}\n\nSTDERR:\n{proc.stderr}",
            encoding="utf-8",
        )
        return base_row

    if not layout_path.is_file():
        base_row["error"] = f"Pipeline exited 0 but {layout_path.name} was not created."
        return base_row

    try:
        stats = inspect_scene_outputs(scene_dir, expected_bodies=expected_bodies)
        base_row.update(stats)
        base_row["status"] = "PASS"
        base_row["error"] = ""
    except FileNotFoundError as exc:
        base_row["status"] = "FAIL"
        base_row["error"] = f"Pipeline exited 0 but output mesh missing ({exc})."
    except Exception as exc:
        base_row["status"] = "MESH_ERROR"
        base_row["error"] = str(exc)

    return base_row


def main() -> None:
    parser = argparse.ArgumentParser(description="Run We3DAnything benchmark suite.")
    parser.add_argument("--manifest", type=Path, default=REPO_ROOT / "benchmarks" / "manifest.json")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--hunyuan-dir", type=Path, default=Path("/content/Hunyuan3D-2"))
    parser.add_argument("--model-id", type=str, default="tencent/Hunyuan3D-2")
    parser.add_argument("--subfolder", type=str, default=None)
    parser.add_argument("--iou-threshold", type=float, default=0.60)
    parser.add_argument("--max-objects", type=int, default=8)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--octree-resolution", type=int, default=256)
    parser.add_argument("--num-chunks", type=int, default=20000)
    parser.add_argument("--category", type=str, default=None, help="Run only one stress category.")
    parser.add_argument("--only", type=str, default=None, help="Run only one case ID.")
    parser.add_argument("--skip-existing", action="store_true", help="Skip cases whose scene outputs already exist.")
    args = parser.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    cases = manifest["cases"]

    if args.category:
        cases = [c for c in cases if c["category"] == args.category]
    if args.only:
        cases = [c for c in cases if c["id"] == args.only]

    if not cases:
        raise SystemExit("No benchmark cases matched your filters.")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []

    print(f"Running suite '{manifest.get('suite_name', 'default')}' ({len(cases)} cases) -> {args.out_dir}\n")
    for idx, case in enumerate(cases, start=1):
        print(f"[{idx}/{len(cases)}] {case['id']} ({case['category']}) ...", flush=True)
        row = run_case(case, args.input_dir, args.out_dir, args)
        results.append(row)

        if row["status"] in {"PASS", "SKIPPED_EXISTS"}:
            frag_tag = " [FRAGMENTED!]" if row["fragmented"] else ""
            print(
                f"  -> {row['status']} | {row['runtime_sec']}s | "
                f"objs={row['object_count']} | {row['faces']:,} faces | "
                f"bodies={row['body_count']}{frag_tag} | watertight={row['is_watertight']}"
            )
        else:
            print(f"  -> {row['status']} | {row['error']}")

    # Write CSV & JSON reports
    csv_path = args.out_dir / "benchmark_summary.csv"
    json_path = args.out_dir / "benchmark_results.json"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(results)

    json_path.write_text(
        json.dumps(
            {
                "suite_name": manifest.get("suite_name"),
                "model_id": args.model_id,
                "steps": args.steps,
                "octree_resolution": args.octree_resolution,
                "results": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    passed = sum(1 for r in results if r["status"] in {"PASS", "SKIPPED_EXISTS"})
    frag = sum(1 for r in results if r["fragmented"])
    print(f"\nBenchmark finished: {passed}/{len(results)} succeeded, {frag} fragmented.")
    print(f"Summary CSV : {csv_path}")
    print(f"Full JSON   : {json_path}")


if __name__ == "__main__":
    main()
