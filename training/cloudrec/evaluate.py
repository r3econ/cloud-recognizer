"""Evaluates the exported model on a manifest split and writes the report."""
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Sequence

import numpy as np

from .config import RecognizerConfig
from .decision import decide
from .labels import CLEAR_SKY, NOT_SKY, read_labels
from .prepare import read_manifest
from .preprocess import load_upright, mean_brightness, to_model_input
from .tflite_runner import TFLiteClassifier

DEFAULT_THRESHOLDS = tuple(round(0.20 + 0.05 * i, 2) for i in range(11))
MIN_SKY_COVERAGE = 0.80


@dataclass(frozen=True)
class EvalResult:
    probabilities: np.ndarray  # (n, labels)
    brightness: np.ndarray     # (n,)
    true_idx: np.ndarray       # (n,)
    labels: list[str]


def evaluate(model_path: Path, labels_path: Path, manifest_path: Path, prepared_dir: Path,
             split: str = "test") -> EvalResult:
    labels = read_labels(labels_path)
    classifier = TFLiteClassifier(model_path)
    rows = [r for r in read_manifest(manifest_path) if r.split == split]
    probabilities, brightness = [], []
    for r in rows:
        tensor = to_model_input(load_upright(prepared_dir / r.path))
        probabilities.append(classifier.predict(tensor))
        brightness.append(mean_brightness(tensor))
    return EvalResult(np.array(probabilities, dtype=np.float32), np.array(brightness),
                      np.array([labels.index(r.label) for r in rows]), labels)


def metrics(result: EvalResult) -> dict:
    n_labels = len(result.labels)
    predicted = np.argmax(result.probabilities, axis=1)
    top3 = np.argsort(-result.probabilities, axis=1, kind="stable")[:, :3]
    confusion = np.zeros((n_labels, n_labels), dtype=int)
    for t, p in zip(result.true_idx, predicted):
        confusion[t, p] += 1
    per_class = {}
    for i, label in enumerate(result.labels):
        mask = result.true_idx == i
        count = int(mask.sum())
        per_class[label] = {"count": count, "top1": float(np.mean(predicted[mask] == i)) if count else None}
    return {
        "labels": list(result.labels),
        "n": int(len(result.true_idx)),
        "top1": float(np.mean(predicted == result.true_idx)),
        "top3": float(np.mean([t in row for t, row in zip(result.true_idx, top3)])),
        "per_class": per_class,
        "confusion": confusion.tolist(),
    }


def threshold_table(result: EvalResult, config: RecognizerConfig,
                    thresholds: Sequence[float] = DEFAULT_THRESHOLDS) -> list[dict]:
    true_labels = [result.labels[i] for i in result.true_idx]
    rows = []
    for threshold in thresholds:
        cfg = replace(config, min_confidence=threshold)
        decisions = [decide(p, result.labels, b, cfg) for p, b in zip(result.probabilities, result.brightness)]
        sky = [(t, d) for t, d in zip(true_labels, decisions) if t != NOT_SKY]
        answered = [(t, d) for t, d in sky if d.state in ("cloud", "clear_sky")]  # "uncertain" is a hedge
        correct = [1 for t, d in answered
                   if (d.state == "cloud" and d.predictions[0].label == t) or (d.state == "clear_sky" and t == CLEAR_SKY)]
        negatives = [d for t, d in zip(true_labels, decisions) if t == NOT_SKY]
        rows.append({
            "threshold": threshold,
            "sky_coverage": len(answered) / len(sky) if sky else 0.0,
            "answered_accuracy": len(correct) / len(answered) if answered else 0.0,
            "not_sky_rejected": sum(d.state == "not_sky" for d in negatives) / len(negatives) if negatives else 0.0,
        })
    return rows


def pick_threshold(table: list[dict]) -> float:
    """Highest answered accuracy among thresholds that still answer ≥ 80 % of sky photos; lower wins ties."""
    candidates = [r for r in table if r["sky_coverage"] >= MIN_SKY_COVERAGE] or [min(table, key=lambda r: r["threshold"])]
    return max(candidates, key=lambda r: (r["answered_accuracy"], -r["threshold"]))["threshold"]


def _confusion_png(m: dict, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    labels, confusion = m["labels"], np.array(m["confusion"])
    fig, ax = plt.subplots(figsize=(9, 8))
    ax.imshow(confusion, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels, rotation=60, ha="right")
    ax.set_yticks(range(len(labels)), labels)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for (i, j), v in np.ndenumerate(confusion):
        if v:
            ax.text(j, i, str(v), ha="center", va="center", fontsize=7,
                    color="white" if v > confusion.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def write_report(m: dict, table: list[dict], out_dir: Path, chosen_threshold: float | None = None) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "metrics.json").write_text(json.dumps({**m, "thresholds": table, "chosen_threshold": chosen_threshold},
                                                     indent=2) + "\n")
    _confusion_png(m, out_dir / "confusion_matrix.png")
    lines = ["# Evaluation report", "",
             f"Held-out test photos: {m['n']}", "",
             f"- Top-1 accuracy: {m['top1']:.1%}",
             f"- Top-3 accuracy: {m['top3']:.1%}", "",
             "## Per class", "", "| Label | Photos | Top-1 |", "|---|---:|---:|"]
    for label, row in m["per_class"].items():
        top1 = "–" if row["top1"] is None else f"{row['top1']:.1%}"
        lines.append(f"| {label} | {row['count']} | {top1} |")
    lines += ["", "## Confidence threshold", "",
              "`sky coverage` = share of sky photos that get an answer; `answered accuracy` = share of those "
              "answers that are right; `not-sky rejected` = share of non-sky photos answered \"Point at the sky\".", "",
              "| Threshold | Sky coverage | Answered accuracy | Not-sky rejected |", "|---:|---:|---:|---:|"]
    for row in table:
        mark = " **(chosen)**" if chosen_threshold is not None and row["threshold"] == chosen_threshold else ""
        lines.append(f"| {row['threshold']:.2f}{mark} | {row['sky_coverage']:.1%} | {row['answered_accuracy']:.1%} "
                     f"| {row['not_sky_rejected']:.1%} |")
    lines += ["", "![Confusion matrix](confusion_matrix.png)", ""]
    (out_dir / "report.md").write_text("\n".join(lines))
