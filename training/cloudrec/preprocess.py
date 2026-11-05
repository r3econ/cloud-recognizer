"""Reference preprocessing: center-crop square → antialiased bilinear resize → rotate clockwise.

The mobile packages port these exact steps (including `resize_rgb`) rather than using a platform resampler,
because resamplers differ enough to change the model's answer.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

VALID_ROTATIONS = (0, 90, 180, 270)


def resize_weights(in_size: int, out_size: int) -> list[tuple[int, np.ndarray]]:
    """Per output pixel: (first input index, normalized weights).

    PIL's BILINEAR coefficients: a tent filter whose support widens with the shrink factor
    (antialiasing), sampled at half-pixel centres.
    """
    scale = in_size / out_size
    filter_scale = max(scale, 1.0)
    support = 1.0 * filter_scale
    taps = []
    for i in range(out_size):
        center = (i + 0.5) * scale
        lo = max(int(center - support + 0.5), 0)
        hi = min(int(center + support + 0.5), in_size)
        x = (np.arange(lo, hi, dtype=np.float64) - center + 0.5) / filter_scale
        w = np.clip(1.0 - np.abs(x), 0.0, None)
        total = w.sum()
        taps.append((lo, (w / total if total != 0 else w).astype(np.float32)))
    return taps


def resize_rgb(pixels: np.ndarray, size: int) -> np.ndarray:
    """Resize an (H, W, 3) image to (size, size, 3) float32: horizontal pass, then vertical, no rounding."""
    src = np.asarray(pixels, dtype=np.float32)
    h, w = src.shape[:2]
    horizontal = np.empty((h, size, 3), np.float32)
    for i, (lo, weights) in enumerate(resize_weights(w, size)):
        horizontal[:, i] = np.tensordot(src[:, lo:lo + len(weights)], weights, axes=([1], [0]))
    out = np.empty((size, size, 3), np.float32)
    for i, (lo, weights) in enumerate(resize_weights(h, size)):
        out[i] = np.tensordot(weights, horizontal[lo:lo + len(weights)], axes=([0], [0]))
    return out


def load_upright(path: Path) -> Image.Image:
    with Image.open(path) as img:
        img.load()
        return ImageOps.exif_transpose(img).convert("RGB")


def to_model_input(image: Image.Image, rotation_degrees_clockwise: int = 0, size: int = 224) -> np.ndarray:
    if rotation_degrees_clockwise not in VALID_ROTATIONS:
        raise ValueError(f"rotation must be one of {VALID_ROTATIONS}, got {rotation_degrees_clockwise}")
    pixels = np.asarray(image.convert("RGB"))
    h, w = pixels.shape[:2]
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2  # offsets round down
    tensor = resize_rgb(pixels[top:top + s, left:left + s], size)
    return np.ascontiguousarray(np.rot90(tensor, k=-rotation_degrees_clockwise // 90))


def mean_brightness(tensor: np.ndarray) -> float:
    return float(np.mean(tensor, dtype=np.float64))
