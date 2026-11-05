"""JSON fixtures that the iOS and Android packages must reproduce."""
import json
import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from .config import RecognizerConfig
from .decision import Smoother, decide
from .pipeline import classify
from .prepare import ManifestRow
from .preprocess import load_upright, mean_brightness, to_model_input
from .tflite_runner import TFLiteClassifier

TENSOR_FIXTURES = ("cumulus", "clear_sky", "synthetic_not_sky")
# Platforms resize slightly differently; an entry is "robust" when that can't flip its top label or state.
MIN_TOP_MARGIN = 0.15
MIN_THRESHOLD_MARGIN = 0.10
MIN_BRIGHTNESS_MARGIN = 3.0


def _vector(labels: list[str], **values: float) -> list[float]:
    v = np.zeros(len(labels), np.float32)
    for label, x in values.items():
        v[labels.index(label)] = x
    return [float(x) for x in v]


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def make_decision_cases(labels: list[str], config: RecognizerConfig) -> dict:
    t = config.min_confidence  # threshold cases are built around the shipped value
    scenarios = [
        ("cloud_top3_sorted", dict(cumulus=.6, stratocumulus=.2, altocumulus=.1, not_sky=.1), 120.0),
        ("low_confidence_is_uncertain", dict(cumulus=t - .05, stratus=t - .07, cirrus=t - .09), 120.0),
        ("low_confidence_clear_sky", dict(clear_sky=t - .05, cirrus=t - .07, stratus=t - .09), 120.0),
        ("threshold_is_inclusive", dict(cumulus=t, stratus=t - .1, cirrus=t - .1), 120.0),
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


def write_provisional_contract(model_dir: Path) -> None:
    """Before a model exists: default labels and config, written only where missing; fixtures follow what's there."""
    from .config import load_config, save_config
    from .labels import ALL_LABELS, read_labels, write_labels
    if not (model_dir / "labels.json").exists():
        write_labels(list(ALL_LABELS), model_dir / "labels.json")
    if not (model_dir / "recognizer_config.json").exists():
        save_config(RecognizerConfig(), model_dir / "recognizer_config.json")
    write_contract_fixtures(model_dir, read_labels(model_dir / "labels.json"),
                            load_config(model_dir / "recognizer_config.json"))


def _top_margin(probabilities: np.ndarray) -> float:
    top2 = np.sort(np.asarray(probabilities, dtype=np.float64))[::-1][:2]
    return float(top2[0] - top2[1])


def is_robust(probabilities: np.ndarray, mean_brightness: float, config: RecognizerConfig,
              exact_input: bool = False) -> bool:
    """True when small cross-platform preprocessing differences can't change the top label or the state."""
    if exact_input:
        return True
    if _top_margin(probabilities) < MIN_TOP_MARGIN:
        return False
    if abs(mean_brightness - config.min_mean_brightness) < MIN_BRIGHTNESS_MARGIN:
        return False
    if mean_brightness < config.min_mean_brightness:
        return True  # dark: brightness alone decides the state
    return abs(float(np.max(probabilities)) - config.min_confidence) >= MIN_THRESHOLD_MARGIN


def _checkerboard(width: int = 640, height: int = 480, block: int = 40) -> Image.Image:
    colors = np.random.default_rng(0).integers(0, 256, (height // block, width // block, 3), dtype=np.uint8)
    return Image.fromarray(colors.repeat(block, axis=0).repeat(block, axis=1), "RGB")


CAMERA_FIXTURE_SIZE = (960, 720)  # a camera-sized frame: the large-shrink case live frames hit


def _uint8_tensor(image: Image.Image, rotation: int, config: RecognizerConfig) -> np.ndarray:
    return np.clip(np.rint(to_model_input(image, rotation, config.input_size)), 0, 255).astype(np.uint8)


def _raw_original(row: ManifestRow, raw_dir: Path | None) -> Path | None:
    if raw_dir is None or not row.path.startswith(f"images/{row.label}/{row.source}_"):
        return None
    stem = Path(row.path).stem[len(row.source) + 1:]
    matches = sorted(p for p in (raw_dir / row.source).rglob(f"{stem}.*")
                     if "__MACOSX" not in p.parts and not p.name.startswith("._"))
    return matches[0] if matches else None


def _camera_frame(image: Image.Image) -> Image.Image:
    """Center-crop to 4:3 and scale to the camera fixture size."""
    w, h = image.size
    target_w, target_h = CAMERA_FIXTURE_SIZE
    crop_w, crop_h = (w, round(w * target_h / target_w)) if w * target_h <= h * target_w else (round(h * target_w / target_h), h)
    left, top = (w - crop_w) // 2, (h - crop_h) // 2
    return image.crop((left, top, left + crop_w, top + crop_h)).resize(CAMERA_FIXTURE_SIZE, Image.LANCZOS)


def make_image_fixtures(rows: list[ManifestRow], prepared_dir: Path, classifier: TFLiteClassifier,
                        labels: list[str], config: RecognizerConfig, out_dir: Path,
                        raw_dir: Path | None = None) -> None:
    """Photos (with rotation), their preprocessed tensors, exact model inputs, and the reference answers.

    Per label, the first test-split IMGW photo whose reference answer is robust is used; if none is, the first one.
    All images are lossless PNG so platform JPEG decoders can't make them differ.
    """
    images, tensors, preprocessed = out_dir / "images", out_dir / "tensors", out_dir / "preprocessed"
    for folder in (images, tensors, preprocessed):
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
    entries: list[tuple[str, int]] = []

    def robust_photo(image: Image.Image) -> bool:
        tensor = to_model_input(image, 0, config.input_size)
        return is_robust(classifier.predict(tensor), mean_brightness(tensor), config)

    test_imgw = sorted((r for r in rows if r.split == "test" and r.source == "imgw"), key=lambda r: r.path)
    chosen_rows: dict[str, ManifestRow] = {}
    for label in labels:
        candidates = [r for r in test_imgw if r.label == label]
        if not candidates:
            continue
        row = next((r for r in candidates if robust_photo(load_upright(prepared_dir / r.path))), candidates[0])
        chosen_rows[label] = row
        load_upright(prepared_dir / row.path).save(images / f"{label}.png")
        entries.append((f"{label}.png", 0))
    if "cumulus" in chosen_rows:
        # stored rotated 90° counter-clockwise, so it must be rotated 90° clockwise to be upright
        load_upright(images / "cumulus.png").transpose(Image.Transpose.ROTATE_90).save(images / "cumulus_rot90.png")
        entries.append(("cumulus_rot90.png", 90))
        raw = _raw_original(chosen_rows["cumulus"], raw_dir)
        _camera_frame(load_upright(raw) if raw else load_upright(images / "cumulus.png")).save(images / "camera.png")
        entries.append(("camera.png", 0))
    _checkerboard().save(images / "synthetic_not_sky.png")
    entries.append(("synthetic_not_sky.png", 0))
    Image.new("RGB", (640, 480)).save(images / "black.png")
    entries.append(("black.png", 0))

    pipeline = []
    for file, rotation in entries:
        image = load_upright(images / file)
        probabilities, decision = classify(image, rotation, classifier, labels, config)
        brightness = mean_brightness(to_model_input(image, rotation, config.input_size))
        Image.fromarray(_uint8_tensor(image, rotation, config), "RGB").save(preprocessed / file)
        pipeline.append({"file": file, "rotationDegreesClockwise": rotation,
                         "probabilities": [float(p) for p in probabilities],
                         "topLabel": labels[int(np.argmax(probabilities))], "state": decision.state,
                         "topMargin": _top_margin(probabilities),
                         "robust": is_robust(probabilities, brightness, config, exact_input=file == "black.png"),
                         "preprocessed": file})
    _write_json(out_dir / "expected_pipeline.json", pipeline)

    tensor_entries = []
    for name in TENSOR_FIXTURES:
        source = next((images / f for f, _ in entries if Path(f).stem == name), None)
        if source is None:
            continue
        pixels = _uint8_tensor(load_upright(source), 0, config)
        Image.fromarray(pixels, "RGB").save(tensors / f"{name}.png")  # PIL writes no ICC/gamma chunks
        tensor_entries.append({"file": f"{name}.png",
                               "probabilities": [float(p) for p in classifier.predict(pixels.astype(np.float32))]})
    _write_json(out_dir / "expected_tensor.json", tensor_entries)
