import numpy as np
import pytest
from PIL import Image

from cloudrec.config import RecognizerConfig
from cloudrec.export import export_tflite
from cloudrec.labels import ALL_LABELS
from cloudrec.pipeline import classify
from cloudrec.preprocess import to_model_input
from cloudrec.tflite_runner import TFLiteClassifier


def test_export_shapes_and_parity_with_keras(tiny_tflite):
    keras_model, path = tiny_tflite
    clf = TFLiteClassifier(path)
    x = np.random.default_rng(0).uniform(0, 255, (224, 224, 3)).astype(np.float32)
    assert clf.input_shape == (1, 224, 224, 3)
    out = clf.predict(x)
    assert out.shape == (len(ALL_LABELS),)
    assert np.max(np.abs(out - keras_model(x[None]).numpy()[0])) < 1e-2


def test_export_rejects_oversize(tmp_path, saved_model_dir):
    with pytest.raises(ValueError):
        export_tflite(saved_model_dir, tmp_path / "m.tflite", max_bytes=1000)
    assert not (tmp_path / "m.tflite").exists()


def test_pipeline_classify_uses_reference_preprocessing(tiny_tflite):
    clf = TFLiteClassifier(tiny_tflite[1])
    image = Image.new("RGB", (320, 240), (90, 140, 200))
    probs, decision = classify(image, 90, clf, list(ALL_LABELS), RecognizerConfig())
    assert np.allclose(probs, clf.predict(to_model_input(image, 90)))
    assert decision.state in ("cloud", "uncertain", "clear_sky", "not_sky")


def test_pipeline_black_image_is_not_sky(tiny_tflite):
    clf = TFLiteClassifier(tiny_tflite[1])
    _, decision = classify(Image.new("RGB", (64, 64)), 0, clf, list(ALL_LABELS), RecognizerConfig())
    assert decision.state == "not_sky"
