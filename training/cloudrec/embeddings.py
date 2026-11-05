"""ImageNet features used to find look-alike photos (same scene, burst shots) before splitting."""
from typing import Callable

import numpy as np


def mobilenet_embedder(batch_size: int = 64, weights: str | None = "imagenet") -> Callable[[list[np.ndarray]], np.ndarray]:
    import keras
    model = keras.applications.MobileNetV3Large(input_shape=(224, 224, 3), include_top=False,
                                                include_preprocessing=True, pooling="avg", weights=weights)

    def embed(tensors: list[np.ndarray]) -> np.ndarray:
        batches = [model.predict(np.stack(tensors[i:i + batch_size]).astype(np.float32), verbose=0)
                   for i in range(0, len(tensors), batch_size)]
        return np.concatenate(batches).astype(np.float32)

    return embed
