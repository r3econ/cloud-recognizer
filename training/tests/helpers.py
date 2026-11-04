"""Synthetic raw-data trees for tests."""
from pathlib import Path

import numpy as np
from PIL import Image

from cloudrec.labels import ALL_LABELS, CLEAR_SKY, NOT_SKY
from cloudrec.sources import CCSN_CODE_TO_LABEL, IMGW_FOLDER_TO_LABEL

LABEL_TO_CCSN_CODE = {label: code for code, label in CCSN_CODE_TO_LABEL.items()}
LABEL_TO_IMGW_FOLDER = {label: folder for folder, label in IMGW_FOLDER_TO_LABEL.items()}


def noise_image(seed: int, size=(64, 48)) -> Image.Image:
    """Blocky random image; different seeds give clearly different perceptual hashes."""
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 256, (6, 8, 3), dtype=np.uint8)
    return Image.fromarray(blocks).resize(size, Image.NEAREST)


def raw_folder_for(raw: Path, label: str, prefer_imgw: bool = False) -> Path:
    if label == NOT_SKY:
        return raw / "openimages"
    if label == CLEAR_SKY or (prefer_imgw and label in LABEL_TO_IMGW_FOLDER):
        return raw / "imgw" / "samples" / LABEL_TO_IMGW_FOLDER[label]
    return raw / "ccsn" / "CCSN" / LABEL_TO_CCSN_CODE[label]


def build_raw_tree(raw: Path, per_label: int = 14, labels=ALL_LABELS, prefer_imgw: bool = False) -> Path:
    seed = 0
    for label in labels:
        folder = raw_folder_for(raw, label, prefer_imgw)
        folder.mkdir(parents=True, exist_ok=True)
        for i in range(per_label):
            noise_image(seed).save(folder / f"{label}_{i:02d}.jpg", quality=95)
            seed += 1
    return raw
