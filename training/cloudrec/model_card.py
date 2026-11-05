"""Renders model/MODEL_CARD.md."""
from .config import RecognizerConfig
from .labels import CLEAR_SKY, NOT_SKY

SOURCES = {
    "imgw": ("IMGW-PIB cloud atlas sample (Polish national weather service; professional station observers)",
             "CC BY 4.0",
             "Kopeć, Duniec, Bochenek, Figurski (2024), Quarterly Journal of the Royal Meteorological Society, "
             "doi:10.1002/qj.4865"),
    "ccsn": ("CCSN — Cirrus Cumulus Stratus Nimbus", "CC0 1.0",
             "Zhang et al. (2018), Geophysical Research Letters 45, doi:10.1029/2018GL077787. "
             "Image provenance is undocumented: confirm before a public release"),
    "openimages": ("Open Images V7 validation images without sky or cloud labels (\"not sky\" examples)",
                   "CC BY 2.0 (images), CC BY 4.0 (annotations)",
                   "Training only; no images are redistributed"),
    "extra": ("Additional labelled photos (training/data/raw/extra)", "license: record before release", ""),
}


def _pct(x) -> str:
    return "–" if x is None else f"{x:.1%}"


def render_model_card(prepare_report: dict, metrics: dict, globe: dict | None, labels: list[str],
                      config: RecognizerConfig, model_version: str) -> str:
    cloud_labels = [label for label in labels if label not in (CLEAR_SKY, NOT_SKY)]
    per_source: dict[str, int] = {}
    for counts in prepare_report["counts"].values():
        for source, n in counts.items():
            per_source[source] = per_source.get(source, 0) + n

    lines = [
        "# Cloud Recognizer model card", "",
        f"Model version **{model_version}**.", "",
        "## Overview", "",
        "Classifies a photo of the sky into a cloud type, on the phone, with no network access.",
        "",
        "- File: `cloud_classifier.tflite` (LiteRT / TensorFlow Lite, float16 weights)",
        f"- Input: float32 `[1, {config.input_size}, {config.input_size}, 3]`, RGB, values 0–255 "
        "(center-cropped square, bilinear resize, rotated upright)",
        f"- Output: float32 `[1, {len(labels)}]` softmax in `labels.json` order",
        "",
        "## Labels", "",
        f"- Cloud types: {', '.join(cloud_labels)}",
        f"- `{CLEAR_SKY}`: sky with no clouds",
        f"- `{NOT_SKY}`: anything that isn't sky",
        "",
        f"Runtime settings (`recognizer_config.json`): minimum confidence {config.min_confidence}, "
        f"minimum mean brightness {config.min_mean_brightness}, smoothing window {config.smoothing_window_seconds} s, "
        f"top {config.top_k} answers.", "",
        "## Training data", "",
        "| Source | License | Photos | Attribution |", "|---|---|---:|---|",
    ]
    for source, n in sorted(per_source.items()):
        name, license_, attribution = SOURCES.get(source, (source, "license: record before release", ""))
        lines.append(f"| {name} | {license_} | {n} | {attribution} |")
    lines += ["", "| Label | Photos |", "|---|---:|"]
    lines += [f"| {label} | {sum(c.values())} |" for label, c in sorted(prepare_report["counts"].items())]
    lines += [
        "", "## Pretrained weights", "",
        "Fine-tuned from Keras Applications `MobileNetV3Large` ImageNet weights, released under Apache 2.0. "
        "Those weights were trained on ImageNet, whose images carry their own non-commercial research terms; "
        "SRF legal reviews this before a public release.", "",
        "## Evaluation", "",
        f"Held-out test split of {metrics['n']} photos. Exact duplicates, IMGW shots taken within 10 minutes, and "
        "look-alike neighbouring photos are kept in the same split; a few same-scene pairs that don't look "
        "alike to the feature extractor may still cross.", "",
        f"- Top-1 accuracy: {_pct(metrics['top1'])}",
        f"- Top-3 accuracy: {_pct(metrics['top3'])}", "",
        "| Label | Test photos | Top-1 |", "|---|---:|---:|",
    ]
    lines += [f"| {label} | {row['count']} | {_pct(row['top1'])} |" for label, row in metrics["per_class"].items()]
    if globe:
        lines += ["", f"Real phone photos (NASA GLOBE, {globe['n']} photos, coarser merged labels): "
                      f"hit rate {_pct(globe['hit_rate'])}. Nimbostratus can't be scored there."]
    lines += [
        "", "See `eval/report.md` for the confusion matrix and the confidence-threshold table.", "",
        "## Intended use and limits", "",
        "- Intended for a casual \"what cloud is that?\" answer in consumer apps, shown with a confidence score.",
        "- One label per photo: mixed skies get the dominant type; the next two guesses are shown too.",
        "- Expect confusion between look-alike types (Altocumulus/Cirrocumulus, Altostratus/Cirrostratus/"
        "Nimbostratus, Stratus/Stratocumulus).",
        "- Weaker at night, at sunrise/sunset, through windows, and on photos of screens or prints.",
        "- Not for aviation, forecasting or any safety decision.", "",
        "## Version", "",
        f"{model_version}: first model, trained on public data only (~350 photos per cloud type).", "",
    ]
    return "\n".join(lines)
