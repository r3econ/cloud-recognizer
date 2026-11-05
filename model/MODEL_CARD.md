# Cloud Recognizer model card

Model version **1.0.0**.

## Overview

Classifies a photo of the sky into a cloud type, on the phone, with no network access.

- File: `cloud_classifier.tflite` (LiteRT / TensorFlow Lite, float16 weights)
- Input: float32 `[1, 224, 224, 3]`, RGB, values 0–255 (center-cropped square, bilinear resize, rotated upright)
- Output: float32 `[1, 13]` softmax in `labels.json` order

## Labels

- Cloud types: altocumulus, altostratus, cirrocumulus, cirrostratus, cirrus, contrail, cumulonimbus, cumulus, nimbostratus, stratocumulus, stratus
- `clear_sky`: sky with no clouds
- `not_sky`: anything that isn't sky

Runtime settings (`recognizer_config.json`): minimum confidence 0.35, minimum mean brightness 12.0, smoothing window 1.0 s, top 3 answers.

## Training data

| Source | License | Photos | Attribution |
|---|---|---:|---|
| CCSN — Cirrus Cumulus Stratus Nimbus | CC0 1.0 | 2543 | Zhang et al. (2018), Geophysical Research Letters 45, doi:10.1029/2018GL077787. Image provenance is undocumented: confirm before a public release |
| IMGW-PIB cloud atlas sample (Polish national weather service; professional station observers) | CC BY 4.0 | 1298 | Kopeć, Duniec, Bochenek, Figurski (2024), Quarterly Journal of the Royal Meteorological Society, doi:10.1002/qj.4865 |
| Open Images V7 validation images without sky or cloud labels ("not sky" examples) | CC BY 2.0 (images), CC BY 4.0 (annotations) | 1000 | Training only; no images are redistributed |

| Label | Photos |
|---|---:|
| altocumulus | 341 |
| altostratus | 306 |
| cirrocumulus | 380 |
| cirrostratus | 407 |
| cirrus | 259 |
| clear_sky | 120 |
| contrail | 200 |
| cumulonimbus | 361 |
| cumulus | 302 |
| nimbostratus | 383 |
| not_sky | 1000 |
| stratocumulus | 460 |
| stratus | 322 |

## Pretrained weights

Fine-tuned from Keras Applications `MobileNetV3Large` ImageNet weights, released under Apache 2.0. Those weights were trained on ImageNet, whose images carry their own non-commercial research terms; SRF legal reviews this before a public release.

## Evaluation

Held-out test split of 692 photos. Exact duplicates, IMGW shots taken within 10 minutes, and look-alike neighbouring photos are kept in the same split; a few same-scene pairs that don't look alike to the feature extractor may still cross.

- Top-1 accuracy: 60.4%
- Top-3 accuracy: 85.0%

| Label | Test photos | Top-1 |
|---|---:|---:|
| altocumulus | 49 | 24.5% |
| altostratus | 44 | 34.1% |
| cirrocumulus | 55 | 58.2% |
| cirrostratus | 58 | 34.5% |
| cirrus | 37 | 70.3% |
| clear_sky | 17 | 100.0% |
| contrail | 29 | 89.7% |
| cumulonimbus | 51 | 51.0% |
| cumulus | 43 | 65.1% |
| nimbostratus | 54 | 38.9% |
| not_sky | 143 | 97.9% |
| stratocumulus | 66 | 57.6% |
| stratus | 46 | 37.0% |

Real phone photos (NASA GLOBE, 495 photos, coarser merged labels): hit rate 27.7%. Nimbostratus can't be scored there.

See `eval/report.md` for the confusion matrix and the confidence-threshold table.

## Intended use and limits

- Intended for a casual "what cloud is that?" answer in consumer apps, shown with a confidence score.
- One label per photo: mixed skies get the dominant type; the next two guesses are shown too.
- Expect confusion between look-alike types (Altocumulus/Cirrocumulus, Altostratus/Cirrostratus/Nimbostratus, Stratus/Stratocumulus).
- Weaker at night, at sunrise/sunset, through windows, and on photos of screens or prints.
- Not for aviation, forecasting or any safety decision.

## Version

1.0.0: first model, trained on public data only (~350 photos per cloud type).
