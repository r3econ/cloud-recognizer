"""Runs the exported .tflite file — what ships — rather than the Keras model."""
from pathlib import Path

import numpy as np

try:
    from ai_edge_litert.interpreter import Interpreter
except ImportError:  # pragma: no cover - fallback when the LiteRT wheel is unavailable
    import tensorflow as tf
    Interpreter = tf.lite.Interpreter


class TFLiteClassifier:
    """Single-threaded use only, like the underlying interpreter."""

    def __init__(self, model_path: Path):
        self._interpreter = Interpreter(model_path=str(model_path))
        self._interpreter.allocate_tensors()
        self._input = self._interpreter.get_input_details()[0]
        self._output = self._interpreter.get_output_details()[0]
        self.input_shape = tuple(int(x) for x in self._input["shape"])

    def predict(self, tensor: np.ndarray) -> np.ndarray:
        self._interpreter.set_tensor(self._input["index"], np.asarray(tensor, dtype=np.float32)[None])
        self._interpreter.invoke()
        return self._interpreter.get_tensor(self._output["index"])[0].copy()
