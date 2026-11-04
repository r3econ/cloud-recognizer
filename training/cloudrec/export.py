"""SavedModel → float16-quantized LiteRT (TensorFlow Lite) model."""
from pathlib import Path

MAX_MODEL_BYTES = 10 * 1024 * 1024


def export_tflite(saved_model_dir: Path, out_path: Path, max_bytes: int = MAX_MODEL_BYTES) -> Path:
    import tensorflow as tf
    converter = tf.lite.TFLiteConverter.from_saved_model(str(saved_model_dir))
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    converter.target_spec.supported_types = [tf.float16]
    data = converter.convert()
    if len(data) > max_bytes:
        raise ValueError(f"model is {len(data)} bytes, over the {max_bytes}-byte budget")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(data)
    return out_path
