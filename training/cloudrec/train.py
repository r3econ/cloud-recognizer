"""Fine-tunes an ImageNet-pretrained MobileNetV3Large on the prepared dataset.

The hyperparameters are starting defaults; the spec leaves tuning to the builder.
"""
import json
import logging
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import keras
import numpy as np
import tensorflow as tf

from .labels import ordered_labels, write_labels
from .prepare import ManifestRow, read_manifest

log = logging.getLogger(__name__)

SEED = 42
BACKBONE_NAME = "backbone"
FINETUNE_FRACTION = 0.4  # top share of backbone layers unfrozen in phase 2
HEAD_LEARNING_RATE = 1e-3
FINETUNE_LEARNING_RATE = 1e-4  # 1e-5 underfit (val 0.60, train 0.69) in the first full run
PATIENCE = 6


@dataclass(frozen=True)
class TrainResult:
    saved_model_dir: Path
    labels: list[str]
    history_path: Path


def build_model(num_classes: int, weights: str | None = "imagenet", input_size: int = 224) -> keras.Model:
    """Input: float32 RGB in 0–255 (normalization happens inside the backbone). Output: softmax."""
    shape = (input_size, input_size, 3)
    inputs = keras.Input(shape, dtype="float32", name="image")
    backbone = keras.applications.MobileNetV3Large(
        input_shape=shape, include_top=False, include_preprocessing=True, pooling="avg", weights=weights)
    backbone.name = BACKBONE_NAME
    x = backbone(inputs, training=False)  # BatchNorm stays in inference mode, also while fine-tuning
    x = keras.layers.Dropout(0.3)(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax", dtype="float32", name="probabilities")(x)
    return keras.Model(inputs, outputs, name="cloud_classifier")


def _decode(path: tf.Tensor) -> tf.Tensor:
    return tf.cast(tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False), tf.float32)


def _center_square(image: tf.Tensor, size: int) -> tf.Tensor:
    shape = tf.shape(image)
    h, w = shape[0], shape[1]
    s = tf.minimum(h, w)
    square = tf.image.crop_to_bounding_box(image, (h - s) // 2, (w - s) // 2, s, s)
    return tf.image.resize(square, (size, size), method="bilinear", antialias=True)


def _augmented(image: tf.Tensor, size: int) -> tf.Tensor:
    shape = tf.shape(image)
    h, w = shape[0], shape[1]
    short = tf.cast(tf.minimum(h, w), tf.float32)
    s = tf.cast(short * tf.random.uniform([], 0.7, 1.0), tf.int32)
    top = tf.random.uniform([], 0, h - s + 1, dtype=tf.int32)
    left = tf.random.uniform([], 0, w - s + 1, dtype=tf.int32)
    x = tf.image.crop_to_bounding_box(image, top, left, s, s)
    x = tf.image.resize(x, (size, size), method="bilinear", antialias=True)
    x = tf.image.random_flip_left_right(x)
    x = tf.image.random_brightness(x, 25.0)
    x = tf.image.random_contrast(x, 0.8, 1.2)
    x = tf.image.random_saturation(x / 255.0, 0.8, 1.2) * 255.0
    return tf.clip_by_value(x, 0.0, 255.0)


def make_dataset(rows: list[ManifestRow], prepared_dir: Path, labels: list[str], split: str,
                 batch_size: int = 32, training: bool = False, input_size: int = 224) -> tf.data.Dataset:
    selected = [r for r in rows if r.split == split]
    paths = [str(prepared_dir / r.path) for r in selected]
    targets = keras.utils.to_categorical([labels.index(r.label) for r in selected], len(labels)).astype(np.float32)
    ds = tf.data.Dataset.from_tensor_slices((paths, targets))
    if training:
        ds = ds.shuffle(len(paths), seed=SEED, reshuffle_each_iteration=True)
    transform = _augmented if training else _center_square
    ds = ds.map(lambda p, y: (transform(_decode(p), input_size), y), num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(batch_size).prefetch(tf.data.AUTOTUNE)


def _class_weights(rows: list[ManifestRow], labels: list[str]) -> dict[int, float]:
    counts = Counter(r.label for r in rows if r.split == "train")
    total = sum(counts.values())
    return {i: total / (len(labels) * counts[label]) for i, label in enumerate(labels) if counts[label]}


def _compile(model: keras.Model, learning_rate: float) -> None:
    model.compile(optimizer=keras.optimizers.Adam(learning_rate),
                  loss=keras.losses.CategoricalCrossentropy(label_smoothing=0.1),
                  metrics=["accuracy"])


def _set_finetune_layers(backbone: keras.Model) -> None:
    backbone.trainable = True
    cut = int(len(backbone.layers) * (1 - FINETUNE_FRACTION))
    for i, layer in enumerate(backbone.layers):
        layer.trainable = i >= cut and not isinstance(layer, keras.layers.BatchNormalization)


def train(manifest_path: Path, prepared_dir: Path, out_dir: Path, *, epochs_head: int = 25,
          epochs_finetune: int = 40, weights: str | None = "imagenet", batch_size: int = 32) -> TrainResult:
    keras.utils.set_random_seed(SEED)
    rows = read_manifest(manifest_path)
    labels = ordered_labels({r.label for r in rows})
    train_ds = make_dataset(rows, prepared_dir, labels, "train", batch_size, training=True)
    val_ds = make_dataset(rows, prepared_dir, labels, "val", batch_size)
    class_weight = _class_weights(rows, labels)

    model = build_model(len(labels), weights)
    backbone = model.get_layer(BACKBONE_NAME)
    history: dict[str, list[float]] = {}

    def fit(epochs: int) -> None:
        stop = keras.callbacks.EarlyStopping(monitor="val_accuracy", patience=PATIENCE, restore_best_weights=True)
        h = model.fit(train_ds, validation_data=val_ds, epochs=epochs, class_weight=class_weight,
                      callbacks=[stop], verbose=2)
        for key, values in h.history.items():
            history.setdefault(key, []).extend(float(v) for v in values)

    backbone.trainable = False
    _compile(model, HEAD_LEARNING_RATE)
    fit(epochs_head)
    _set_finetune_layers(backbone)
    _compile(model, FINETUNE_LEARNING_RATE)
    fit(epochs_finetune)

    out_dir.mkdir(parents=True, exist_ok=True)
    saved_model_dir = out_dir / "saved_model"
    model.export(str(saved_model_dir), format="tf_saved_model", verbose=False)
    model.save(out_dir / "model.keras")
    history_path = out_dir / "history.json"
    history_path.write_text(json.dumps(history, indent=2) + "\n")
    write_labels(labels, out_dir / "labels.json")
    if history.get("val_accuracy"):
        log.info("best val_accuracy: %.4f", max(history["val_accuracy"]))
    return TrainResult(saved_model_dir, labels, history_path)
