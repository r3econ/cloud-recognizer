"""Reference decision and smoothing logic. Both mobile platforms port this exactly.

Comparisons run in float32, the precision the platforms use.
"""
from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from .config import RecognizerConfig
from .labels import CLEAR_SKY, NOT_SKY

State = Literal["cloud", "uncertain", "clear_sky", "not_sky"]


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float


@dataclass(frozen=True)
class Decision:
    state: State
    predictions: tuple[Prediction, ...]


NOT_SKY_DECISION = Decision("not_sky", ())


def decide(probabilities: Sequence[float], labels: Sequence[str], mean_brightness: float,
           config: RecognizerConfig) -> Decision:
    p = np.asarray(probabilities, dtype=np.float32)
    if np.float32(mean_brightness) < np.float32(config.min_mean_brightness):
        return NOT_SKY_DECISION
    top = int(np.argmax(p))  # first maximum = lower index wins ties
    if labels[top] == NOT_SKY:
        return NOT_SKY_DECISION
    if labels[top] == CLEAR_SKY:
        return Decision("clear_sky", ())
    cloud_indices = [i for i, label in enumerate(labels) if label not in (CLEAR_SKY, NOT_SKY)]
    ranked = sorted(cloud_indices, key=lambda i: (-p[i], i))[:config.top_k]
    predictions = tuple(Prediction(labels[i], float(p[i])) for i in ranked)
    # Sky, but no cloud type is confident enough: still offer the best guesses, marked as uncertain.
    state = "uncertain" if p[top] < np.float32(config.min_confidence) else "cloud"
    return Decision(state, predictions)


class Smoother:
    """Mean of the frames seen within the last `window_seconds`."""

    def __init__(self, window_seconds: float):
        self.window_seconds = window_seconds
        self._frames: list[tuple[float, np.ndarray]] = []

    def add(self, t: float, probabilities: Sequence[float]) -> np.ndarray:
        if self._frames and t < self._frames[-1][0]:
            self.reset()
        self._frames.append((t, np.asarray(probabilities, dtype=np.float32)))
        self._frames = [(ft, v) for ft, v in self._frames if t - ft < self.window_seconds]
        return np.mean([v for _, v in self._frames], axis=0).astype(np.float32)

    def reset(self) -> None:
        self._frames = []
