import argparse
import gc
import json
import sys
import time
from pathlib import Path

import torch
from PIL import Image


def run_batch(
    layout_path: Path,
    hunyuan_dir: Path,
    model_id: str = "tencent/Hunyuan3D-2",
    subfolder: str | None = None,
    steps: int = 30,
    octree_resolution: int = 256,
    num_chunks: int = 20000,
    seed: int = 42,
) -> Path:
    if not layout_path.is_file():
        raise FileNotFoundError(f"Layout file not found: {layout_path}")

    scene_dir = layout_path.parent
    layout = json.loads(layout_path.read_text(encoding="utf-8"))
    objects = layout.get("objects", [])
    if not objects:
        raise ValueError(f"No objects listed in layout file: {layout_path}")

    hunyuan_str = str(hunyuan_dir)
    if hunyuan_str not in sys.path:
        sys.path.insert(0, hunyuan_str)

    try:
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            f"Could not import 'hy3dgen.shapegen' from --hunyuan-dir '{hunyuan_dir}'. "
            "Ensure Hunyuan3D-2 is cloned at that path."
        ) from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[Stage 2 - Batch Hunyuan3D] Loading {model_id} once for {len(objects)} object(s)...")

    load_kwargs = {"device": device, "dtype": torch.float16 if device == "cuda" else torch.float32}
    if subfolder:
        load_kwargs["subfolder"] = subfolder
    if "2mini" in model_id:
        load_kwargs["variant"] = "fp16"

    pipeline = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(model_id, **load_kwargs)

    for idx, obj in enumerate(objects, start=1):
        cutout_path = scene_dir / obj["cutout_rgba"]
        if not cutout_path.is_file():
            raise FileNotFoundError(f"Cutout image not found: {cutout_path}")

        out_glb = scene_dir / obj["mesh_glb"]
        out_glb.parent.mkdir(parents=True, exist_ok=True)

        t0 = time.perf_counter()
        with Image.open(cutout_path) as raw_img:
            img = raw_img.convert("RGBA")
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
        num_verts = int(len(mesh.vertices))
        num_faces = int(len(mesh.faces))

        obj["vertices"] = num_verts
        obj["faces"] = num_faces
        obj["runtime_sec"] = round(elapsed, 3)
        layout_path.write_text(json.dumps(layout, indent=2), encoding="utf-8")

        print(
            f"  [{idx}/{len(objects)}] {out_glb.name} | {elapsed:.2f}s | "
            f"{num_faces:,} faces"
        )

        del mesh
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    print(f"[Stage 2 - Batch Hunyuan3D] All {len(objects)} meshes exported under {scene_dir / 'meshes'}")
    return layout_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2 (v3.0): Generate 3D .glb for every instance in layout.json")
    parser.add_argument("--layout", type=Path, required=True)
    parser.add_argument("--hunyuan-dir", type=Path, default=Path("/content/Hunyuan3D-2"))
    parser.add_argument("--model-id", type=str, default="tencent/Hunyuan3D-2")
    parser.add_argument("--subfolder", type=str, default=None)
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--octree-resolution", type=int, default=256)
    parser.add_argument("--num-chunks", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    run_batch(
        layout_path=args.layout,
        hunyuan_dir=args.hunyuan_dir,
        model_id=args.model_id,
        subfolder=args.subfolder,
        steps=args.steps,
        octree_resolution=args.octree_resolution,
        num_chunks=args.num_chunks,
        seed=args.seed,
    )
