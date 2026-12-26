from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage


def merge_masks(masks: list[np.ndarray], fill_holes: bool = True) -> np.ndarray:
    """Combine multiple boolean (H, W) masks into one unified mask."""
    if not masks:
        raise ValueError("No masks were detected for the given prompt.")

    merged = np.logical_or.reduce(masks)
    if fill_holes:
        # Closes tiny internal gaps
        merged = ndimage.binary_fill_holes(merged)
    return merged.astype(bool)


def extract_cutout_rgba(
    image: Image.Image,
    mask: np.ndarray,
    foreground_ratio: float = 0.85,
) -> Image.Image:
    """Apply mask, crop tightly around foreground, and pad into a square RGBA image."""
    rgb = np.array(image.convert("RGB"))
    alpha = (mask.astype(np.uint8) * 255)[..., None]
    rgba = np.concatenate([rgb, alpha], axis=-1)

    ys, xs = np.where(mask)
    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    crop = rgba[y0:y1, x0:x1]

    h, w = crop.shape[:2]
    max_side = max(h, w)
    canvas_size = int(round(max_side / foreground_ratio))

    canvas = np.zeros((canvas_size, canvas_size, 4), dtype=np.uint8)
    pad_y = (canvas_size - h) // 2
    pad_x = (canvas_size - w) // 2
    canvas[pad_y : pad_y + h, pad_x : pad_x + w] = crop

    return Image.fromarray(canvas, mode="RGBA")


def composite_on_midgray(rgba_image: Image.Image) -> Image.Image:
    """Composite RGBA cutout onto neutral 0.5 gray RGB for TripoSR."""
    arr = np.array(rgba_image.convert("RGBA")).astype(np.float32) / 255.0
    rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
    return Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")


def save_debug_overlay(image: Image.Image, mask: np.ndarray, out_path: Path) -> None:
    """Save a red-tinted mask overlay so you can verify extraction before 3D."""
    base = np.array(image.convert("RGB")).astype(np.float32)
    tint = np.zeros_like(base)
    tint[:, :, 0] = 255.0  # Red highlight
    blended = np.where(mask[..., None], base * 0.6 + tint * 0.4, base * 0.35)
    Image.fromarray(blended.astype(np.uint8)).save(out_path)

    