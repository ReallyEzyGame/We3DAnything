import argparse
import gc
import inspect
import json
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import (
    AutoModelForDepthEstimation,
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    DPTImageProcessor,
    SamModel,
    SamProcessor,
)

from utils.mask_ops import extract_cutout_rgba, fill_small_holes


def normalize_prompt(prompt: str) -> str:
    parts = [p.strip().lower().rstrip(".") for p in prompt.replace(",", ".").split(".")]
    parts = [p for p in parts if p]
    if not parts:
        raise ValueError("Prompt must contain at least one object label.")
    return ". ".join(parts) + "."


def sanitize_label(raw_label: object) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", str(raw_label).strip().lower()).strip("_")
    return cleaned or "object"


def mask_iou(m1: np.ndarray, m2: np.ndarray) -> float:
    inter = np.logical_and(m1, m2).sum()
    union = np.logical_or(m1, m2).sum()
    return float(inter / union) if union > 0 else 0.0


def deduplicate_instances(
    instances: list[dict],
    iou_thresh: float = 0.6,
    min_area_ratio: float = 0.002,
    total_pixels: int = 1,
) -> list[dict]:
    """Keep highest-scoring non-overlapping instance masks."""
    ranked = sorted(instances, key=lambda x: x["score"], reverse=True)
    kept = []
    for inst in ranked:
        area_ratio = inst["mask"].sum() / max(total_pixels, 1)
        if area_ratio < min_area_ratio:
            continue
        if any(mask_iou(inst["mask"], prev["mask"]) > iou_thresh for prev in kept):
            continue
        kept.append(inst)
    return kept


def save_instance_overlay(image: Image.Image, instances: list[dict], out_path: Path) -> None:
    """Color-code each detected instance mask for quick visual verification."""
    palette = [
        (230, 57, 70),
        (42, 157, 143),
        (233, 196, 106),
        (69, 123, 157),
        (244, 162, 97),
        (155, 93, 229),
        (0, 187, 249),
        (241, 91, 181),
    ]
    base = np.array(image.convert("RGB")).astype(np.float32)
    canvas = base * 0.35
    for idx, inst in enumerate(instances):
        color = np.array(palette[idx % len(palette)], dtype=np.float32)
        m = inst["mask"][..., None]
        canvas = np.where(m, base * 0.55 + color * 0.45, canvas)
    Image.fromarray(canvas.astype(np.uint8)).save(out_path)


def estimate_depth_map(image: Image.Image, device: str) -> np.ndarray:
    """Estimate relative depth in [0, 1] (0 = closest to camera, 1 = farthest)."""
    depth_id = "depth-anything/Depth-Anything-V2-Small-hf"
    processor = DPTImageProcessor.from_pretrained(depth_id)
    model = AutoModelForDepthEstimation.from_pretrained(depth_id).to(device)

    inputs = processor(images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model(**inputs)

    # Depth Anything V2 outputs disparity (higher = closer)
    disp = F.interpolate(
        outputs.predicted_depth.unsqueeze(1),
        size=image.size[::-1],  # (H, W)
        mode="bicubic",
        align_corners=False,
    ).squeeze().cpu().numpy()

    del model, processor, inputs, outputs
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    d_min, d_max = float(disp.min()), float(disp.max())
    norm_disp = (disp - d_min) / max(d_max - d_min, 1e-6)
    return 1.0 - norm_disp  # Invert so 0.0 = nearest, 1.0 = farthest


def run_decompose(
    image_path: Path,
    prompt: str,
    out_dir: Path,
    box_threshold: float = 0.25,
    text_threshold: float = 0.25,
    iou_threshold: float = 0.60,
    max_objects: int = 8,
    foreground_ratio: float = 0.85,
) -> Path:
    if not image_path.is_file():
        raise FileNotFoundError(f"Input image not found: {image_path}")
    if max_objects < 1:
        raise ValueError(f"max_objects must be >= 1, got {max_objects}.")

    clean_prompt = normalize_prompt(prompt)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    instances_dir = out_dir / "instances"
    instances_dir.mkdir(parents=True, exist_ok=True)

    with Image.open(image_path) as raw_img:
        image = raw_img.convert("RGB")
    img_w, img_h = image.size
    print(f"[Stage 1 - Extract] Image: {image_path.name} ({img_w}x{img_h}) | Prompt: '{clean_prompt}'")

    # 1. Grounding DINO detection
    gd_id = "IDEA-Research/grounding-dino-base"
    gd_processor = AutoProcessor.from_pretrained(gd_id)
    gd_model = AutoModelForZeroShotObjectDetection.from_pretrained(gd_id).to(device)

    gd_inputs = gd_processor(images=image, text=clean_prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        gd_outputs = gd_model(**gd_inputs)

    post_fn = gd_processor.post_process_grounded_object_detection
    sig = inspect.signature(post_fn).parameters
    thresh_key = "threshold" if "threshold" in sig else "box_threshold"

    detections = post_fn(
        gd_outputs,
        gd_inputs.input_ids,
        **{thresh_key: box_threshold, "text_threshold": text_threshold},
        target_sizes=[(img_h, img_w)],
    )[0]

    boxes = detections["boxes"].cpu()
    raw_labels = detections.get("text_labels")
    if raw_labels is None:
        raw_labels = detections.get("labels", [])
    labels = list(raw_labels)
    scores = detections["scores"].cpu().tolist()

    if len(boxes) == 0:
        raise RuntimeError(f"No objects detected for '{clean_prompt}'. Try lowering --box-threshold.")

    del gd_model, gd_processor, gd_inputs, gd_outputs
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    # 2. SAM per-box segmentation
    sam_id = "facebook/sam-vit-base"
    sam_processor = SamProcessor.from_pretrained(sam_id)
    sam_model = SamModel.from_pretrained(sam_id).to(device)

    sam_inputs = sam_processor(image, input_boxes=[boxes.tolist()], return_tensors="pt").to(device)
    with torch.no_grad():
        sam_outputs = sam_model(**sam_inputs)

    raw_masks = sam_processor.image_processor.post_process_masks(
        sam_outputs.pred_masks.cpu(),
        sam_inputs["original_sizes"].cpu(),
        sam_inputs["reshaped_input_sizes"].cpu(),
    )[0]
    iou_scores = sam_outputs.iou_scores[0].cpu()

    raw_instances = []
    for i in range(len(boxes)):
        best_idx = int(torch.argmax(iou_scores[i]))
        mask = fill_small_holes(raw_masks[i, best_idx].numpy().astype(bool), max_hole_ratio=0.005)
        raw_label = labels[i] if i < len(labels) else "object"
        raw_instances.append(
            {
                "label": sanitize_label(raw_label),
                "score": float(scores[i]),
                "mask": mask,
            }
        )

    del sam_model, sam_processor, sam_inputs, sam_outputs
    gc.collect()
    if device == "cuda":
        torch.cuda.empty_cache()

    # 3. Deduplicate overlapping instances & cap max count
    instances = deduplicate_instances(
        raw_instances,
        iou_thresh=iou_threshold,
        total_pixels=img_w * img_h,
    )[:max_objects]

    if not instances:
        raise RuntimeError(
            f"No valid object masks remained after filtering {len(raw_instances)} raw detection(s) "
            f"for '{clean_prompt}'."
        )

    print(f"  Kept {len(instances)} unique instance(s) from {len(raw_instances)} raw detections.")

    # 4. Estimate relative depth map
    depth_map = estimate_depth_map(image, device=device)

    # Save visual debug maps
    save_instance_overlay(image, instances, out_dir / "scene_instances_overlay.png")
    depth_vis = ((1.0 - depth_map) * 255.0).clip(0, 255).astype(np.uint8)
    Image.fromarray(depth_vis).save(out_dir / "depth_preview.png")

    # 5. Export per-instance cutouts & layout.json
    layout_objects = []
    for idx, inst in enumerate(instances):
        mask = inst["mask"]
        ys, xs = np.where(mask)
        x0, x1 = int(xs.min()), int(xs.max())
        y0, y1 = int(ys.min()), int(ys.max())

        obj_id = f"obj_{idx:02d}_{inst['label']}"
        cutout_path = instances_dir / f"{obj_id}_rgba.png"
        rgba = extract_cutout_rgba(image, mask, foreground_ratio=foreground_ratio)
        rgba.save(cutout_path)

        median_depth = float(np.median(depth_map[mask]))
        layout_objects.append(
            {
                "id": obj_id,
                "label": inst["label"],
                "score": round(inst["score"], 4),
                "cutout_rgba": str(cutout_path.relative_to(out_dir)),
                "mesh_glb": f"meshes/{obj_id}.glb",
                "bbox_px": [x0, y0, x1, y1],
                "center_norm": [
                    round(((x0 + x1 + 1) * 0.5) / img_w, 4),
                    round(((y0 + y1 + 1) * 0.5) / img_h, 4),
                ],
                "size_norm": [
                    round((x1 - x0 + 1) / img_w, 4),
                    round((y1 - y0 + 1) / img_h, 4),
                ],
                "rel_depth": round(median_depth, 4),  # 0.0 = nearest, 1.0 = farthest
            }
        )
        print(f"  [{idx:02d}] {obj_id:24s} | score={inst['score']:.2f} | rel_depth={median_depth:.3f}")

    layout = {
        "source_image": image_path.name,
        "image_width": img_w,
        "image_height": img_h,
        "prompt": clean_prompt,
        "objects": layout_objects,
    }
    layout_path = out_dir / "layout.json"
    layout_path.write_text(json.dumps(layout, indent=2), encoding="utf-8")
    print(f"[Stage 1 - Decompose] Saved layout: {layout_path}")
    return layout_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 1 (v3.0): Split image into per-object cutouts + depth layout")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", type=str, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--iou-threshold", type=float, default=0.60)
    parser.add_argument("--max-objects", type=int, default=8)
    parser.add_argument("--foreground-ratio", type=float, default=0.85)
    args = parser.parse_args()

    run_decompose(
        image_path=args.image,
        prompt=args.prompt,
        out_dir=args.out_dir,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        iou_threshold=args.iou_threshold,
        max_objects=args.max_objects,
        foreground_ratio=args.foreground_ratio,
    )
