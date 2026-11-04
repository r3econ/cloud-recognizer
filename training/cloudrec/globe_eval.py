"""Real-world check on NASA GLOBE citizen phone photos (CLOUD GAZE labels).

GLOBE labels are multi-select and coarser than ours, so a prediction counts as a hit when the
top answer falls inside any group the volunteers selected. Photos are cached locally and never
committed.
"""
import csv
import hashlib
import json
import logging
import random
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

from .config import load_config
from .decision import Decision
from .download import fetch
from .labels import read_labels
from .pipeline import classify
from .preprocess import load_upright
from .tflite_runner import TFLiteClassifier

log = logging.getLogger(__name__)

GLOBE_CSV_URL = "https://zenodo.org/api/records/7853217/files/GAZECloudTypeAll_20230328.csv/content"
GLOBE_CSV_NAME = "GAZECloudTypeAll_20230328.csv"
DIRECTIONS = ("North", "East", "South", "West", "Up")
GROUP_COLUMNS = ("Clearsky", "Cirrus/Cirrostratus", "Cirrocumulus/Altocumulus", "Altostratus/Stratus",
                 "Stratocumulus", "Cumulus", "Cumulonimbus", "Contrails", "Smoke/Haze", "Dust")

GLOBE_GROUP_TO_LABELS: dict[str, frozenset[str]] = {
    "clearsky": frozenset({"clear_sky"}),
    "cirrus/cirrostratus": frozenset({"cirrus", "cirrostratus"}),
    "cirrocumulus/altocumulus": frozenset({"cirrocumulus", "altocumulus"}),
    "altostratus/stratus": frozenset({"altostratus", "stratus"}),
    "stratocumulus": frozenset({"stratocumulus"}),
    "cumulus": frozenset({"cumulus"}),
    "cumulonimbus": frozenset({"cumulonimbus"}),
    "contrails": frozenset({"contrail"}),
    "smoke/haze": frozenset(),
    "dust": frozenset(),
}


@dataclass(frozen=True)
class GlobeItem:
    photo_url: str
    groups: frozenset[str]
    direction: str = ""


def _allowed(groups: frozenset[str]) -> frozenset[str]:
    return frozenset().union(*(GLOBE_GROUP_TO_LABELS.get(g, frozenset()) for g in groups))


def usable(item: GlobeItem) -> bool:
    return bool(_allowed(item.groups))


def is_hit(decision: Decision, groups: frozenset[str]) -> bool:
    allowed = _allowed(groups)
    if decision.state == "cloud":
        return decision.predictions[0].label in allowed
    if decision.state == "clear_sky":
        return "clear_sky" in allowed
    return False


def load_globe_items(csv_path: Path) -> list[GlobeItem]:
    items = []
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            for direction in DIRECTIONS:
                url = row.get(f"{direction} Image URL")
                if not url:
                    continue
                groups = frozenset(g.lower() for g in GROUP_COLUMNS if row.get(f"{direction} {g}") == "1")
                items.append(GlobeItem(url, groups, direction))
    return items


def _rate(hits: int, n: int) -> float | None:
    return hits / n if n else None


def run_globe_eval(model_dir: Path, cache_dir: Path, limit: int = 500, seed: int = 42) -> dict:
    csv_path = fetch(GLOBE_CSV_URL, cache_dir / GLOBE_CSV_NAME)
    candidates = [i for i in load_globe_items(csv_path) if usable(i)]
    sample = random.Random(seed).sample(candidates, min(limit, len(candidates)))

    def local_photo(item: GlobeItem) -> Path | None:
        dest = cache_dir / "photos" / f"{hashlib.sha1(item.photo_url.encode()).hexdigest()}.jpg"
        try:
            return fetch(item.photo_url, dest)
        except Exception as error:
            log.warning("skipping GLOBE photo %s: %s", item.photo_url, error)
            return None

    with ThreadPoolExecutor(max_workers=16) as pool:
        photos = list(pool.map(local_photo, sample))

    labels = read_labels(model_dir / "labels.json")
    config = load_config(model_dir / "recognizer_config.json")
    classifier = TFLiteClassifier(model_dir / "cloud_classifier.tflite")
    hits = n = not_sky = failed = 0
    per_group, per_direction = defaultdict(lambda: [0, 0]), defaultdict(lambda: [0, 0])
    for item, photo in zip(sample, photos):
        if photo is None:
            failed += 1
            continue
        try:
            _, decision = classify(load_upright(photo), 0, classifier, labels, config)
        except Exception as error:
            log.warning("unreadable GLOBE photo %s: %s", item.photo_url, error)
            failed += 1
            continue
        hit = is_hit(decision, item.groups)
        n, hits, not_sky = n + 1, hits + hit, not_sky + (decision.state == "not_sky")
        for group in item.groups:
            per_group[group][0] += 1
            per_group[group][1] += hit
        per_direction[item.direction][0] += 1
        per_direction[item.direction][1] += hit
    return {
        "n": n,
        "failed": failed,
        "hit_rate": _rate(hits, n),
        "not_sky_answers": not_sky,
        "per_group": {g: {"n": c, "hit_rate": _rate(h, c)} for g, (c, h) in sorted(per_group.items())},
        "per_direction": {d: {"n": c, "hit_rate": _rate(h, c)} for d, (c, h) in sorted(per_direction.items())},
    }


GLOBE_SECTION_TITLE = "## Phone photos (GLOBE)"


def write_globe_report(result: dict, eval_dir: Path) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "globe.json").write_text(json.dumps(result, indent=2) + "\n")
    lines = [GLOBE_SECTION_TITLE, "",
             f"{result['n']} NASA GLOBE citizen phone photos ({result['failed']} could not be downloaded or read). "
             "GLOBE's labels merge some types, so an answer counts as right when it falls in any group the "
             "volunteers picked. Nimbostratus has no GLOBE group and can't be scored.", "",
             f"- Hit rate: {result['hit_rate']:.1%}",
             f"- Answered \"Point at the sky\": {result['not_sky_answers']}", "",
             "| GLOBE group | Photos | Hit rate |", "|---|---:|---:|"]
    lines += [f"| {g} | {v['n']} | {v['hit_rate']:.1%} |" for g, v in result["per_group"].items() if v["n"]]
    lines += ["", "| Direction | Photos | Hit rate |", "|---|---:|---:|"]
    lines += [f"| {d} | {v['n']} | {v['hit_rate']:.1%} |" for d, v in result["per_direction"].items() if v["n"]]
    report = eval_dir / "report.md"
    existing = report.read_text().split(GLOBE_SECTION_TITLE)[0].rstrip() + "\n\n" if report.exists() else ""
    report.write_text(existing + "\n".join(lines) + "\n")
