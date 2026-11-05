import json

import numpy as np
import pytest
from PIL import Image

from cloudrec.config import RecognizerConfig
from cloudrec.fixtures import make_image_fixtures
from cloudrec.labels import ALL_LABELS
from cloudrec.pipeline import classify
from cloudrec.prepare import prepare
from cloudrec.preprocess import load_upright, to_model_input
from cloudrec.tflite_runner import TFLiteClassifier
from helpers import build_raw_tree

LABELS, CFG = list(ALL_LABELS), RecognizerConfig()


@pytest.fixture(scope="module")
def fixtures_dir(tmp_path_factory, tiny_tflite):
    tmp = tmp_path_factory.mktemp("fx")
    rows = prepare(build_raw_tree(tmp / "raw", per_label=7, prefer_imgw=True), tmp / "prepared")
    out = tmp / "fixtures"
    make_image_fixtures(rows, tmp / "prepared", TFLiteClassifier(tiny_tflite[1]), LABELS, CFG, out,
                        raw_dir=tmp / "raw")
    return out


def expected(fixtures_dir):
    return json.loads((fixtures_dir / "expected_pipeline.json").read_text())


def entry(fixtures_dir, name):
    return next(e for e in expected(fixtures_dir) if e["file"] == name)


def test_image_fixtures_cover_imgw_labels_and_specials(fixtures_dir):
    files = {e["file"] for e in expected(fixtures_dir)}
    assert {"cumulus.png", "clear_sky.png", "stratus.png", "cumulus_rot90.png", "camera.png",
            "synthetic_not_sky.png", "black.png"} <= files
    assert "contrail.png" not in files  # IMGW has no contrails


def test_photo_fixtures_are_lossless_png(fixtures_dir):
    assert all(e["file"].endswith(".png") for e in expected(fixtures_dir))


def test_camera_sized_fixture(fixtures_dir):
    assert Image.open(fixtures_dir / "images/camera.png").size == (960, 720)
    assert entry(fixtures_dir, "camera.png")["rotationDegreesClockwise"] == 0


def test_preprocessed_references_match_reference(fixtures_dir):
    for e in expected(fixtures_dir):
        ref = Image.open(fixtures_dir / "preprocessed" / e["preprocessed"])
        assert ref.size == (224, 224) and "icc_profile" not in ref.info and "gamma" not in ref.info
        tensor = to_model_input(load_upright(fixtures_dir / "images" / e["file"]), e["rotationDegreesClockwise"])
        assert np.array_equal(np.asarray(ref), np.clip(np.rint(tensor), 0, 255).astype(np.uint8)), e["file"]


def test_image_fixtures_reproduce(fixtures_dir, tiny_tflite):
    clf = TFLiteClassifier(tiny_tflite[1])
    for e in expected(fixtures_dir):
        probs, d = classify(load_upright(fixtures_dir / "images" / e["file"]), e["rotationDegreesClockwise"], clf,
                            LABELS, CFG)
        assert np.allclose(probs, e["probabilities"], atol=1e-6), e["file"]
        assert d.state == e["state"] and LABELS[int(np.argmax(probs))] == e["topLabel"], e["file"]


def test_black_fixture_is_not_sky(fixtures_dir):
    assert entry(fixtures_dir, "black.png")["state"] == "not_sky"


def test_entries_record_robustness(fixtures_dir):
    for e in expected(fixtures_dir):
        p = sorted(e["probabilities"], reverse=True)
        assert e["topMargin"] == pytest.approx(p[0] - p[1], abs=1e-6), e["file"]
        assert isinstance(e["robust"], bool), e["file"]
    assert entry(fixtures_dir, "black.png")["robust"]  # identical all-zero input on every platform


def test_is_robust_rule():
    from cloudrec.fixtures import is_robust
    cfg = RecognizerConfig(min_confidence=0.3)
    assert is_robust(np.array([.7, .2, .1]), 120.0, cfg)
    assert not is_robust(np.array([.45, .40, .15]), 120.0, cfg)  # top-2 too close
    assert not is_robust(np.array([.35, .15, .10, .10, .10, .10, .10]), 120.0, cfg)  # too close to the threshold
    assert is_robust(np.array([.35, .15, .10, .10, .10, .10, .10]), 5.0, cfg)  # dark: brightness decides the state
    assert not is_robust(np.array([.7, .2, .1]), 13.0, cfg)  # brightness too close to its threshold
    assert is_robust(np.array([.4, .39, .21]), 0.0, cfg, exact_input=True)  # all-zero input is identical everywhere


def test_rotated_fixture_matches_upright(fixtures_dir):
    up, rot = entry(fixtures_dir, "cumulus.png"), entry(fixtures_dir, "cumulus_rot90.png")
    assert rot["rotationDegreesClockwise"] == 90 and up["rotationDegreesClockwise"] == 0
    assert rot["topLabel"] == up["topLabel"]
    assert np.max(np.abs(np.array(rot["probabilities"]) - up["probabilities"])) < 0.02


def test_tensor_pngs_are_model_inputs(fixtures_dir, tiny_tflite):
    clf = TFLiteClassifier(tiny_tflite[1])
    tensors = json.loads((fixtures_dir / "expected_tensor.json").read_text())
    assert {t["file"] for t in tensors} == {"cumulus.png", "clear_sky.png", "synthetic_not_sky.png"}
    for t in tensors:
        image = Image.open(fixtures_dir / "tensors" / t["file"])
        assert image.size == (224, 224) and image.mode == "RGB"
        assert "icc_profile" not in image.info and "gamma" not in image.info
        pixels = np.asarray(image, dtype=np.float32)
        assert np.allclose(clf.predict(pixels), t["probabilities"], atol=1e-6)
