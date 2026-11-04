"""Normalizes raw sources into one labelled tree with a duplicate-aware train/val/test split."""
import csv
import json
import logging
import random
from collections import defaultdict
from dataclasses import astuple, dataclass, fields
from pathlib import Path
from typing import Iterator, Sequence

import imagehash
import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold

from .labels import ALL_LABELS, NOT_SKY
from .preprocess import load_upright
from .sources import CCSN_CODE_TO_LABEL, IMGW_FOLDER_TO_LABEL

log = logging.getLogger(__name__)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
MAX_SHORT_SIDE = 320
JPEG_QUALITY = 92
N_FOLDS = 7  # fold 0 → test, fold 1 → val, folds 2–6 → train (~14 / 14 / 72 %)


@dataclass(frozen=True)
class ManifestRow:
    path: str
    label: str
    source: str
    group: int
    split: str


def _is_macos_metadata(path: Path) -> bool:
    """Archive leftovers: __MACOSX folders and AppleDouble `._name` files."""
    return "__MACOSX" in path.parts or path.name.startswith("._")


def _images_in(folder: Path) -> list[Path]:
    return sorted(p for p in folder.rglob("*")
                  if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS and not _is_macos_metadata(p))


def _label_folders(root: Path, names) -> list[Path]:
    return sorted(p for p in root.rglob("*") if p.is_dir() and p.name in names and not _is_macos_metadata(p))


def _discover(raw_dir: Path, use_ccsn: bool, skipped: list[dict]) -> Iterator[tuple[Path, str, str]]:
    """Yields (file, label, source) for every raw image, in a stable order."""
    if use_ccsn and (raw_dir / "ccsn").is_dir():
        for folder in _label_folders(raw_dir / "ccsn", CCSN_CODE_TO_LABEL):
            for f in _images_in(folder):
                yield f, CCSN_CODE_TO_LABEL[folder.name], "ccsn"
    if (raw_dir / "imgw").is_dir():
        for folder in _label_folders(raw_dir / "imgw", IMGW_FOLDER_TO_LABEL):
            for f in _images_in(folder):
                yield f, IMGW_FOLDER_TO_LABEL[folder.name], "imgw"
    if (raw_dir / "openimages").is_dir():
        for f in _images_in(raw_dir / "openimages"):
            yield f, NOT_SKY, "openimages"
    if (raw_dir / "extra").is_dir():
        for folder in sorted(p for p in (raw_dir / "extra").iterdir() if p.is_dir()):
            if folder.name not in ALL_LABELS:
                skipped.append({"file": str(folder.relative_to(raw_dir)), "reason": f"unknown label folder '{folder.name}'"})
                continue
            for f in _images_in(folder):
                yield f, folder.name, "extra"


def _resized(image: Image.Image) -> Image.Image:
    w, h = image.size
    short = min(w, h)
    if short <= MAX_SHORT_SIDE:
        return image
    scale = MAX_SHORT_SIDE / short
    return image.resize((round(w * scale), round(h * scale)), Image.BILINEAR)


def _popcount64(x: np.ndarray) -> np.ndarray:
    return np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(axis=1)


def assign_groups(hashes: Sequence[int], max_distance: int = 6, chunk: int = 512) -> list[int]:
    """Union-find over 64-bit perceptual hashes; images within `max_distance` bits share a group."""
    n = len(hashes)
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    h = np.array([int(x) & 0xFFFF_FFFF_FFFF_FFFF for x in hashes], dtype=np.uint64)
    for start in range(0, n, chunk):
        block = h[start:start + chunk]
        for offset, value in enumerate(block):
            i = start + offset
            if i + 1 >= n:
                continue
            distances = _popcount64(np.bitwise_xor(h[i + 1:], value))
            for j in np.nonzero(distances <= max_distance)[0]:
                a, b = find(i), find(i + 1 + int(j))
                if a != b:
                    parent[max(a, b)] = min(a, b)
    roots, numbering = [find(i) for i in range(n)], {}
    return [numbering.setdefault(r, len(numbering)) for r in roots]


def split_groups(labels: Sequence[str], groups: Sequence[int], seed: int = 42) -> list[str]:
    fold_of_group: dict[int, int] = {}
    unique_groups = sorted(set(groups))
    largest_class = max((labels.count(label) for label in set(labels)), default=0)
    if len(unique_groups) >= N_FOLDS and largest_class >= N_FOLDS:
        kfold = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed)
        for fold, (_, test_idx) in enumerate(kfold.split(np.zeros(len(labels)), labels, groups)):
            for i in test_idx:
                fold_of_group[groups[i]] = fold
    else:  # tiny datasets (tests): spread groups round-robin
        shuffled = unique_groups[:]
        random.Random(seed).shuffle(shuffled)
        fold_of_group = {g: i % N_FOLDS for i, g in enumerate(shuffled)}
    names = {0: "test", 1: "val"}
    return [names.get(fold_of_group[g], "train") for g in groups]


def prepare(raw_dir: Path, out_dir: Path, *, use_ccsn: bool = True) -> list[ManifestRow]:
    skipped: list[dict] = []
    entries: list[tuple[str, str, str, int]] = []  # (relative path, label, source, phash)
    taken: set[str] = set()
    for f, label, source in _discover(raw_dir, use_ccsn, skipped):
        try:
            image = _resized(load_upright(f))
        except Exception as error:
            skipped.append({"file": str(f.relative_to(raw_dir)), "reason": f"{type(error).__name__}: {error}"})
            continue
        name, n = f"{source}_{f.stem}.jpg", 1
        while f"{label}/{name}" in taken:
            name, n = f"{source}_{f.stem}_{n}.jpg", n + 1
        rel = f"images/{label}/{name}"
        taken.add(f"{label}/{name}")
        (out_dir / rel).parent.mkdir(parents=True, exist_ok=True)
        image.save(out_dir / rel, quality=JPEG_QUALITY)
        entries.append((rel, label, source, int(str(imagehash.phash(image)), 16)))

    entries.sort(key=lambda e: e[0])
    groups = assign_groups([e[3] for e in entries])
    splits = split_groups([e[1] for e in entries], groups) if entries else []
    rows = [ManifestRow(rel, label, source, g, s) for (rel, label, source, _), g, s in zip(entries, groups, splits)]

    counts: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    for r in rows:
        counts[r.label][r.source] += 1
    report = {"counts": {k: dict(v) for k, v in sorted(counts.items())}, "skipped": skipped}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "prepare_report.json").write_text(json.dumps(report, indent=2) + "\n")
    write_manifest(rows, out_dir / "manifest.csv")
    log.info("prepared %d images (%d skipped)", len(rows), len(skipped))
    return rows


def write_manifest(rows: list[ManifestRow], path: Path) -> None:
    with open(path, "w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow([fld.name for fld in fields(ManifestRow)])
        writer.writerows(astuple(r) for r in rows)


def read_manifest(path: Path) -> list[ManifestRow]:
    with open(path, newline="") as f:
        return [ManifestRow(r["path"], r["label"], r["source"], int(r["group"]), r["split"]) for r in csv.DictReader(f)]
