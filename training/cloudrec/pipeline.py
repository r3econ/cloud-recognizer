"""Reference end-to-end classification: preprocess → model → decide."""
import numpy as np
from PIL import Image

from .config import RecognizerConfig
from .decision import Decision, decide
from .preprocess import mean_brightness, to_model_input
from .tflite_runner import TFLiteClassifier


def classify(image: Image.Image, rotation_degrees_clockwise: int, classifier: TFLiteClassifier,
             labels: list[str], config: RecognizerConfig) -> tuple[np.ndarray, Decision]:
    tensor = to_model_input(image, rotation_degrees_clockwise, config.input_size)
    probabilities = classifier.predict(tensor)
    return probabilities, decide(probabilities, labels, mean_brightness(tensor), config)
