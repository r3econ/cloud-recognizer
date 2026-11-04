# Cloud Recognizer

An on-device cloud-type recognizer for mobile apps. Point the phone at the sky
and get the cloud type (Cumulus, Stratus, Cirrus, …) with a confidence score.
It ships as a Swift package for iOS and a library for Android, both running the
same TensorFlow Lite (LiteRT) model with no network access.

See the [design](docs/superpowers/specs/2026-10-29-cloud-recognizer-design.md)
for intent, scope and decisions.

## Training

The model, its label list, runtime settings and the cross-platform test fixtures
live in [`model/`](model/). They are produced by the Python package in
[`training/`](training/) (Python 3.12):

```bash
cd training
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/pytest
.venv/bin/python -m cloudrec download     # CCSN, IMGW sample, Open Images negatives (~2.3 GB)
.venv/bin/python -m cloudrec prepare      # normalize + duplicate-aware train/val/test split
.venv/bin/python -m cloudrec train        # fine-tune MobileNetV3Large (CPU: ~30 min)
.venv/bin/python -m cloudrec export       # → model/cloud_classifier.tflite + labels.json
.venv/bin/python -m cloudrec evaluate     # pick minConfidence on val, report on test → model/eval/
.venv/bin/python -m cloudrec globe-eval   # check on NASA GLOBE phone photos
.venv/bin/python -m cloudrec fixtures     # parity fixtures for iOS and Android
.venv/bin/python -m cloudrec card         # model/MODEL_CARD.md
cd .. && scripts/sync_model.sh            # copy model/ into the iOS and Android packages
```

`scripts/sync_model.sh --check` fails when the packages' copies are out of date.

**Adding data:** put labelled photos in `training/data/raw/extra/<label id>/`
(for example `extra/cumulus/`), record their license in [`NOTICE`](NOTICE), and
re-run from `prepare`. Label ids are listed in `model/labels.json`.

## Licenses

Training data and pretrained-weight attributions are in [`NOTICE`](NOTICE); the
[model card](model/MODEL_CARD.md) lists sources, counts, evaluation results and
known limits.
