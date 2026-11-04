"""Runtime settings shared by both platforms (recognizer_config.json)."""
import json
from dataclasses import asdict, dataclass
from pathlib import Path

_JSON_KEYS = {
    "input_size": "inputSize",
    "min_confidence": "minConfidence",
    "min_mean_brightness": "minMeanBrightness",
    "smoothing_window_seconds": "smoothingWindowSeconds",
    "max_frames_per_second": "maxFramesPerSecond",
    "top_k": "topK",
}


@dataclass(frozen=True)
class RecognizerConfig:
    input_size: int = 224
    min_confidence: float = 0.4
    min_mean_brightness: float = 12.0
    smoothing_window_seconds: float = 1.0
    max_frames_per_second: float = 5.0
    top_k: int = 3

    def to_json_dict(self) -> dict:
        return {_JSON_KEYS[k]: v for k, v in asdict(self).items()}


def load_config(path: Path) -> RecognizerConfig:
    data = json.loads(path.read_text())
    return RecognizerConfig(**{k: data[v] for k, v in _JSON_KEYS.items()})


def save_config(cfg: RecognizerConfig, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg.to_json_dict(), indent=2) + "\n")
