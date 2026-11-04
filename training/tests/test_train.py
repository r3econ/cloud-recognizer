import numpy as np
import pytest
import tensorflow as tf

from cloudrec.labels import ordered_labels
from cloudrec.prepare import prepare
from cloudrec.preprocess import load_upright, to_model_input
from cloudrec.train import build_model, make_dataset, train
from helpers import build_raw_tree


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("prep")
    rows = prepare(build_raw_tree(tmp / "raw", per_label=7), tmp / "prepared")
    return rows, tmp / "prepared", ordered_labels({r.label for r in rows})


def test_build_model_output_matches_labels():
    m = build_model(12, weights=None)
    out = m(np.zeros((2, 224, 224, 3), np.float32)).numpy()
    assert out.shape == (2, 12) and np.allclose(out.sum(1), 1, atol=1e-5)


def test_make_dataset_shapes_and_range(prepared):
    rows, prepared_dir, labels = prepared
    x, y = next(iter(make_dataset(rows, prepared_dir, labels, "train", batch_size=4, training=True)))
    assert x.shape == (4, 224, 224, 3) and x.dtype == tf.float32
    assert float(tf.reduce_min(x)) >= 0 and float(tf.reduce_max(x)) <= 255
    assert y.shape == (4, len(labels)) and np.allclose(y.numpy().sum(1), 1)


def test_eval_dataset_matches_reference_preprocessing(prepared):
    rows, prepared_dir, labels = prepared
    row = next(r for r in rows if r.split == "test")
    x, y = next(iter(make_dataset([row], prepared_dir, labels, "test", batch_size=1)))
    ref = to_model_input(load_upright(prepared_dir / row.path))
    assert np.mean(np.abs(x.numpy()[0] - ref)) < 2.0
    assert labels[int(np.argmax(y.numpy()[0]))] == row.label


def test_train_smoke(prepared, tmp_path):
    rows, prepared_dir, labels = prepared
    r = train(prepared_dir / "manifest.csv", prepared_dir, tmp_path / "art", epochs_head=1, epochs_finetune=1, weights=None)
    assert (r.saved_model_dir / "saved_model.pb").exists()
    assert (tmp_path / "art/labels.json").exists() and r.labels == labels
    assert r.history_path.exists()
