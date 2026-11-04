"""Downloads the raw training sources into training/data/raw/."""
import csv
import logging
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

log = logging.getLogger(__name__)

CCSN_URL = "https://dataverse.harvard.edu/api/access/dataset/:persistentId/?persistentId=doi:10.7910/DVN/CADDPD"
IMGW_URL = "https://danepubliczne.imgw.pl/repositoryData/acc%20group/1.0/cloud_atlas_imgw_genera_samples.zip"
OPEN_IMAGES_LABELS_URL = "https://storage.googleapis.com/openimages/v7/oidv7-val-annotations-human-imagelabels.csv"
OPEN_IMAGES_CLASSES_URL = "https://storage.googleapis.com/openimages/v7/oidv7-class-descriptions.csv"
OPEN_IMAGES_IMAGE_URL = "https://open-images-dataset.s3.amazonaws.com/validation/{image_id}.jpg"

SKY_DISPLAY_NAMES = {"Sky", "Cloud"}
TIMEOUT_SECONDS = 60


def fetch(url: str, dest: Path) -> Path:
    """Download `url` to `dest` unless it already exists; never leaves a partial file behind."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=TIMEOUT_SECONDS) as response:
            response.raise_for_status()
            with open(part, "wb") as f:
                for chunk in response.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
        part.rename(dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise
    return dest


def _extract_recursively(archive: Path, out_dir: Path) -> None:
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(out_dir)
    for nested in sorted(out_dir.rglob("*.zip")):
        target = nested.with_suffix("")
        if not target.exists():
            _extract_recursively(nested, target)


def _download_archive(url: str, raw_dir: Path, name: str) -> Path:
    out_dir = raw_dir / name
    done = out_dir / ".done"
    if done.exists():
        return out_dir
    archive = fetch(url, raw_dir / "_downloads" / f"{name}.zip")
    _extract_recursively(archive, out_dir)
    done.touch()
    return out_dir


def download_ccsn(raw_dir: Path) -> Path:
    return _download_archive(CCSN_URL, raw_dir, "ccsn")


def download_imgw(raw_dir: Path) -> Path:
    return _download_archive(IMGW_URL, raw_dir, "imgw")


def select_negative_ids(image_labels_csv: Path, class_descriptions_csv: Path, count: int, seed: int = 42) -> list[str]:
    """Image ids with no human-verified Sky or Cloud label, sampled deterministically."""
    with open(class_descriptions_csv, newline="") as f:
        sky_mids = {row["LabelName"] for row in csv.DictReader(f) if row["DisplayName"] in SKY_DISPLAY_NAMES}
    all_ids, excluded = set(), set()
    with open(image_labels_csv, newline="") as f:
        for row in csv.DictReader(f):
            all_ids.add(row["ImageID"])
            if row["LabelName"] in sky_mids and float(row["Confidence"]) == 1:
                excluded.add(row["ImageID"])
    candidates = sorted(all_ids - excluded)
    return random.Random(seed).sample(candidates, min(count, len(candidates)))


def download_openimages_negatives(raw_dir: Path, count: int = 1000, seed: int = 42) -> Path:
    out_dir = raw_dir / "openimages"
    downloads = raw_dir / "_downloads"
    labels_csv = fetch(OPEN_IMAGES_LABELS_URL, downloads / "oidv7-val-annotations-human-imagelabels.csv")
    classes_csv = fetch(OPEN_IMAGES_CLASSES_URL, downloads / "oidv7-class-descriptions.csv")
    ids = select_negative_ids(labels_csv, classes_csv, count, seed)

    def fetch_image(image_id: str) -> bool:
        try:
            fetch(OPEN_IMAGES_IMAGE_URL.format(image_id=image_id), out_dir / f"{image_id}.jpg")
            return True
        except Exception as error:  # one missing image must not stop the batch
            log.warning("skipping Open Images %s: %s", image_id, error)
            return False

    with ThreadPoolExecutor(max_workers=16) as pool:
        ok = sum(pool.map(fetch_image, ids))
    log.info("Open Images negatives: %d of %d downloaded", ok, len(ids))
    return out_dir
