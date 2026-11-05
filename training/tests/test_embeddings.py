import numpy as np

from cloudrec.embeddings import mobilenet_embedder


def test_mobilenet_embedder_shapes():
    embed = mobilenet_embedder(batch_size=2, weights=None)
    out = embed([np.zeros((224, 224, 3), np.float32), np.full((224, 224, 3), 255, np.float32),
                 np.full((224, 224, 3), 128, np.float32)])
    assert out.shape[0] == 3 and out.ndim == 2 and out.dtype == np.float32
