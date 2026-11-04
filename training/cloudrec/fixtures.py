"""JSON fixtures that the iOS and Android packages must reproduce."""
import json
from pathlib import Path

import numpy as np

from .config import RecognizerConfig
from .decision import Smoother, decide


def _vector(labels: list[str], **values: float) -> list[float]:
    v = np.zeros(len(labels), np.float32)
    for label, x in values.items():
        v[labels.index(label)] = x
    return [float(x) for x in v]


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def make_decision_cases(labels: list[str], config: RecognizerConfig) -> dict:
    scenarios = [
        ("cloud_top3_sorted", dict(cumulus=.6, stratocumulus=.2, altocumulus=.1, not_sky=.1), 120.0),
        ("low_confidence_is_not_sky", dict(cumulus=.35, stratus=.33, cirrus=.32), 120.0),
        ("threshold_is_inclusive", dict(cumulus=.4, stratus=.3, cirrus=.3), 120.0),
        ("not_sky_on_top", dict(not_sky=.5, cumulus=.45, stratus=.05), 120.0),
        ("clear_sky", dict(clear_sky=.7, cirrus=.3), 120.0),
        ("dark_frame_is_not_sky", dict(cumulus=.9, stratus=.1), 11.9),
        ("brightness_threshold_is_inclusive", dict(cumulus=.9, stratus=.1), 12.0),
        ("ties_prefer_lower_index", dict(cirrus=.45, altocumulus=.45, stratus=.1), 120.0),
        ("special_labels_excluded", dict(cumulus=.5, clear_sky=.3, not_sky=.15, stratus=.05), 120.0),
    ]
    cases = []
    for name, values, brightness in scenarios:
        probabilities = _vector(labels, **values)
        d = decide(probabilities, labels, brightness, config)
        cases.append({
            "name": name,
            "probabilities": probabilities,
            "meanBrightness": brightness,
            "expected": {"state": d.state,
                         "predictions": [{"label": p.label, "confidence": p.confidence} for p in d.predictions]},
        })
    return {"labels": list(labels), "config": config.to_json_dict(), "cases": cases}


def make_smoothing_cases(labels: list[str], config: RecognizerConfig) -> dict:
    scenarios = [
        ("mean_within_window", [(0.0, dict(cumulus=1.0)), (0.5, dict(stratus=1.0)), (0.9, dict(cirrus=1.0))]),
        ("drops_frames_at_window_edge", [(0.0, dict(cumulus=1.0)), (1.0, dict(stratus=1.0))]),
        ("resets_when_time_goes_backwards", [(5.0, dict(cumulus=1.0)), (1.0, dict(stratus=1.0))]),
        ("partial_overlap", [(0.0, dict(cumulus=.8, stratus=.2)), (0.4, dict(cumulus=.4, stratus=.6)),
                             (1.2, dict(stratus=1.0))]),
    ]
    cases = []
    for name, frames in scenarios:
        smoother, out = Smoother(config.smoothing_window_seconds), None
        encoded = []
        for t, values in frames:
            probabilities = _vector(labels, **values)
            encoded.append({"t": t, "probabilities": probabilities})
            out = smoother.add(t, probabilities)
        cases.append({"name": name, "frames": encoded, "expectedSmoothed": [float(x) for x in out]})
    return {"labels": list(labels), "windowSeconds": config.smoothing_window_seconds, "cases": cases}


def write_contract_fixtures(model_dir: Path, labels: list[str], config: RecognizerConfig) -> None:
    _write_json(model_dir / "fixtures" / "decision_cases.json", make_decision_cases(labels, config))
    _write_json(model_dir / "fixtures" / "smoothing_cases.json", make_smoothing_cases(labels, config))
