"""The committed model/ folder must match the reference code: what the mobile packages test against."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cloudrec.config import load_config
from cloudrec.fixtures import make_decision_cases, make_smoothing_cases
from cloudrec.labels import read_labels
from cloudrec.pipeline import classify
from cloudrec.preprocess import load_upright
from cloudrec.tflite_runner import TFLiteClassifier

MODEL = Path(__file__).resolve().parents[2] / "model"
pytestmark = pytest.mark.skipif(not (MODEL / "cloud_classifier.tflite").exists(), reason="no trained model yet")


def test_committed_contract_fixtures_match_shipped_labels_and_config():
    labels, config = read_labels(MODEL / "labels.json"), load_config(MODEL / "recognizer_config.json")
    fixtures = MODEL / "fixtures"
    assert json.loads((fixtures / "decision_cases.json").read_text()) == \
        json.loads(json.dumps(make_decision_cases(labels, config)))
    assert json.loads((fixtures / "smoothing_cases.json").read_text()) == \
        json.loads(json.dumps(make_smoothing_cases(labels, config)))


def test_committed_pipeline_fixtures_reproduce_with_committed_model():
    labels, config = read_labels(MODEL / "labels.json"), load_config(MODEL / "recognizer_config.json")
    classifier = TFLiteClassifier(MODEL / "cloud_classifier.tflite")
    assert classifier.predict(np.zeros((224, 224, 3), np.float32)).shape == (len(labels),)
    for e in json.loads((MODEL / "fixtures/expected_pipeline.json").read_text()):
        image = load_upright(MODEL / "fixtures/images" / e["file"])
        probabilities, decision = classify(image, e["rotationDegreesClockwise"], classifier, labels, config)
        assert np.allclose(probabilities, e["probabilities"], atol=1e-6), e["file"]
        assert decision.state == e["state"], e["file"]
        assert (MODEL / "fixtures/preprocessed" / e["preprocessed"]).exists(), e["file"]
