from pathlib import Path
import numpy as np
from PIL import Image
from scipy import ndimage


def fill_small_holes(mask: np.ndarray, max_hole_ratio: float = 0.005) -> np.ndarray:
    """Fill tiny pinhole artifacts while preserving real hollow openings (lenses, handles)."""
    mask = mask.astype(bool)
    if max_hole_ratio <= 0.0 or not mask.any():
        return mask

    filled = ndimage.binary_fill_holes(mask)
    holes = filled & ~mask
    if not holes.any():
        return mask

    max_hole_pixels = max(1, int(mask.sum() * max_hole_ratio))
    labeled, num_holes = ndimage.label(holes)
    if num_holes == 0:
        return mask

    hole_sizes = np.bincount(labeled.ravel(), minlength=num_holes + 1)
    fill_lookup = np.zeros(num_holes + 1, dtype=bool)
    fill_lookup[1:] = hole_sizes[1:] <= max_hole_pixels

    return (mask | fill_lookup[labeled]).astype(bool)


def merge_masks(
    masks: list[np.ndarray],
    fill_holes: bool = True,
    max_hole_ratio: float = 0.005,
) -> np.ndarray:
    """Combine multiple boolean (H, W) masks into one unified mask."""
    if not masks:
        raise ValueError("No masks were detected for the given prompt.")

    merged = np.logical_or.reduce(masks).astype(bool)
    if fill_holes:
        merged = fill_small_holes(merged, max_hole_ratio=max_hole_ratio)
    return merged


def extract_cutout_rgba(
    image: Image.Image,
    mask: np.ndarray,
    foreground_ratio: float = 0.85,
) -> Image.Image:
    """Apply mask, crop tightly around foreground, and pad into a square RGBA image."""
    if not (0.0 < foreground_ratio <= 1.0):
        raise ValueError(f"foreground_ratio must be in (0.0, 1.0], got {foreground_ratio}.")

    rgb = np.array(image.convert("RGB"))
    if mask.shape != rgb.shape[:2]:
        raise ValueError(f"Mask shape {mask.shape} does not match image dimensions {rgb.shape[:2]}.")

    mask_bool = mask.astype(bool)
    alpha = (mask_bool.astype(np.uint8) * 255)[..., None]
    rgba = np.concatenate([rgb, alpha], axis=-1)

    ys, xs = np.where(mask_bool)
    if len(ys) == 0:
        raise ValueError("Mask is empty; cannot extract cutout.")

    y0, y1 = ys.min(), ys.max() + 1
    x0, x1 = xs.min(), xs.max() + 1
    crop = rgba[y0:y1, x0:x1]

    h, w = crop.shape[:2]
    max_side = max(h, w)
    canvas_size = max(max_side, int(round(max_side / foreground_ratio)))

    canvas = np.zeros((canvas_size, canvas_size, 4), dtype=np.uint8)
    pad_y = (canvas_size - h) // 2
    pad_x = (canvas_size - w) // 2
    canvas[pad_y : pad_y + h, pad_x : pad_x + w] = crop

    return Image.fromarray(canvas, mode="RGBA")


def composite_on_midgray(rgba_image: Image.Image) -> Image.Image:
    """Composite RGBA cutout onto neutral 0.5 gray RGB."""
    arr = np.array(rgba_image.convert("RGBA")).astype(np.float32) / 255.0
    rgb = arr[:, :, :3] * arr[:, :, 3:4] + (1.0 - arr[:, :, 3:4]) * 0.5
    return Image.fromarray((rgb * 255.0).astype(np.uint8), mode="RGB")


def save_debug_overlay(image: Image.Image, mask: np.ndarray, out_path: Path) -> None:
    """Save a red-tinted mask overlay so you can verify extraction before 3D."""
    base = np.array(image.convert("RGB")).astype(np.float32)
    if mask.shape != base.shape[:2]:
        raise ValueError(f"Mask shape {mask.shape} does not match image dimensions {base.shape[:2]}.")
    tint = np.zeros_like(base)
    tint[:, :, 0] = 255.0
    blended = np.where(mask.astype(bool)[..., None], base * 0.6 + tint * 0.4, base * 0.35)
    Image.fromarray(blended.astype(np.uint8)).save(out_path)

