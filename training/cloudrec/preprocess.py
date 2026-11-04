"""Reference preprocessing: center-crop square → bilinear resize → rotate clockwise.

The mobile packages do the same steps in the same order.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

VALID_ROTATIONS = (0, 90, 180, 270)


def load_upright(path: Path) -> Image.Image:
    with Image.open(path) as img:
        img.load()
        return ImageOps.exif_transpose(img).convert("RGB")


def to_model_input(image: Image.Image, rotation_degrees_clockwise: int = 0, size: int = 224) -> np.ndarray:
    if rotation_degrees_clockwise not in VALID_ROTATIONS:
        raise ValueError(f"rotation must be one of {VALID_ROTATIONS}, got {rotation_degrees_clockwise}")
    w, h = image.size
    s = min(w, h)
    left, top = (w - s) // 2, (h - s) // 2
    square = image.convert("RGB").crop((left, top, left + s, top + s))
    resized = square.resize((size, size), Image.BILINEAR)
    tensor = np.asarray(resized, dtype=np.float32)
    return np.ascontiguousarray(np.rot90(tensor, k=-rotation_degrees_clockwise // 90))


def mean_brightness(tensor: np.ndarray) -> float:
    return float(np.mean(tensor, dtype=np.float64))
