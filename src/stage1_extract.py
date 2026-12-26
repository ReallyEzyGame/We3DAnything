import argparse
import inspect
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoModelForZeroShotObjectDetection,
    AutoProcessor,
    SamModel,
    SamProcessor,
)

from utils.mask_ops import (
    composite_on_midgray,
    extract_cutout_rgba,
    merge_masks,
    save_debug_overlay,
)


def normalize_prompt(prompt: str) -> str:
    """Grounding DINO works best with lowercase, period-separated noun phrases."""
    parts = [p.strip().lower().rstrip(".") for p in prompt.replace(",", ".").split(".") if p.strip()]
    return ". ".join(parts) + "."


def run_extraction(
    image_path: Path,
    prompt: str,
    out_dir: Path,
    box_threshold: float = 0.25,
    text_threshold: float = 0.25,
    foreground_ratio: float = 0.85,
) -> Path:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir.mkdir(parents=True, exist_ok=True)

    image = Image.open(image_path).convert("RGB")
    clean_prompt = normalize_prompt(prompt)
    print(f"[Stage 1] Image: {image_path.name} | Prompt: '{clean_prompt}' | Device: {device}")

    # 1. Detect bounding boxes with Grounding DINO
    gd_id = "IDEA-Research/grounding-dino-tiny"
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
        target_sizes=[image.size[::-1]],
    )[0]

    boxes = detections["boxes"].cpu()
    labels = detections.get("text_labels", detections.get("labels", []))
    scores = detections["scores"].cpu().tolist()

    if len(boxes) == 0:
        raise RuntimeError(
            f"No objects detected for '{clean_prompt}'. Try lowering --box-threshold (e.g., 0.18) "
            "or using simpler object nouns like 'picnic blanket. fruit.'"
        )

    for lbl, sc in zip(labels, scores):
        print(f"  Detected: '{lbl}' (score={sc:.2f})")

    # Free Grounding DINO before loading SAM
    del gd_model, gd_processor, gd_inputs, gd_outputs
    torch.cuda.empty_cache()

    # 2. Segment detected boxes with SAM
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
    )[0]  # shape: (N, 3, H, W)

    iou_scores = sam_outputs.iou_scores[0].cpu()  # shape: (N, 3)
    best_masks = [
        raw_masks[i, int(torch.argmax(iou_scores[i]))].numpy().astype(bool)
        for i in range(len(boxes))
    ]

    # 3. Merge masks and export cutout + debug overlay
    final_mask = merge_masks(best_masks, fill_holes=True)
    stem = image_path.stem

    overlay_path = out_dir / f"{stem}_overlay.png"
    rgba_path = out_dir / f"{stem}_cutout_rgba.png"
    triposr_input_path = out_dir / f"{stem}_cutout_gray.png"

    save_debug_overlay(image, final_mask, overlay_path)
    rgba = extract_cutout_rgba(image, final_mask, foreground_ratio=foreground_ratio)
    rgba.save(rgba_path)
    composite_on_midgray(rgba).save(triposr_input_path)

    print(f"[Stage 1] Saved overlay : {overlay_path}")
    print(f"[Stage 1] Saved cutout  : {triposr_input_path}")
    return triposr_input_path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 1: Prompt-guided 2D object extraction")
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt", type=str, required=True, help="Period-separated nouns, e.g. 'picnic blanket. fruits.'")
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--box-threshold", type=float, default=0.25)
    parser.add_argument("--text-threshold", type=float, default=0.25)
    parser.add_argument("--foreground-ratio", type=float, default=0.85)
    args = parser.parse_args()

    run_extraction(
        image_path=args.image,
        prompt=args.prompt,
        out_dir=args.out_dir,
        box_threshold=args.box_threshold,
        text_threshold=args.text_threshold,
        foreground_ratio=args.foreground_ratio,
    )

    