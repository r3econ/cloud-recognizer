import pytest

from cloudrec.labels import ALL_LABELS


@pytest.fixture(scope="session")
def tiny_model_dirs(tmp_path_factory):
    """An untrained 13-class model exported as a SavedModel (fast; no pretrained weights)."""
    from cloudrec.train import build_model
    tmp = tmp_path_factory.mktemp("tiny")
    model = build_model(len(ALL_LABELS), weights=None)
    model.export(str(tmp / "saved_model"), format="tf_saved_model", verbose=False)
    return model, tmp / "saved_model", tmp


@pytest.fixture(scope="session")
def saved_model_dir(tiny_model_dirs):
    return tiny_model_dirs[1]


@pytest.fixture(scope="session")
def tiny_tflite(tiny_model_dirs):
    """(keras_model, tflite_path) for the untrained 13-class model."""
    from cloudrec.export import export_tflite
    model, saved_model, tmp = tiny_model_dirs
    return model, export_tflite(saved_model, tmp / "tiny.tflite")
