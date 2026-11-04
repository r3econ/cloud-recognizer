"""Label ids shared by the model, the mobile packages and the fixtures."""
import json
from pathlib import Path
from typing import Iterable

CLOUD_LABELS: tuple[str, ...] = (
    "altocumulus", "altostratus", "cirrocumulus", "cirrostratus", "cirrus", "contrail",
    "cumulonimbus", "cumulus", "nimbostratus", "stratocumulus", "stratus",
)
CLEAR_SKY = "clear_sky"
NOT_SKY = "not_sky"
ALL_LABELS: tuple[str, ...] = tuple(sorted(CLOUD_LABELS + (CLEAR_SKY, NOT_SKY)))


def ordered_labels(present: Iterable[str]) -> list[str]:
    """Model output order for the labels present in the training data."""
    present = set(present)
    unknown = present - set(ALL_LABELS)
    if unknown:
        raise ValueError(f"unknown labels: {sorted(unknown)}")
    missing = {CLEAR_SKY, NOT_SKY} - present
    if missing:
        raise ValueError(f"required labels missing: {sorted(missing)}")
    return sorted(present)


def write_labels(labels: list[str], path: Path, model_version: str = "1.0.0") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"modelVersion": model_version, "labels": list(labels)}, indent=2) + "\n")


def read_labels(path: Path) -> list[str]:
    return json.loads(path.read_text())["labels"]
