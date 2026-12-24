"""Artifact-aware Keras inference with safe behavior before models arrive."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
MANIFEST_PATH = MODELS_DIR / "model_manifest.json"
ARCHITECTURES = ("Basic CNN", "Improved CNN", "MobileNetV2", "EfficientNetB0")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    path: Path | None
    input_size: tuple[int, int]
    class_names: tuple[str, ...]
    preprocessing: str

    @property
    def artifact_ready(self) -> bool:
        return self.path is not None and self.path.exists()


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    inference_ms: float
    probabilities: dict[str, float]


class InferenceUnavailable(RuntimeError):
    """Raised when model integration is incomplete or invalid."""


def _default_spec(name: str) -> ModelSpec:
    # Display dimensions are only preview defaults. The manifest becomes the
    # source of truth as soon as a trained artifact is integrated.
    size = (224, 224) if name in {"MobileNetV2", "EfficientNetB0"} else (128, 128)
    return ModelSpec(name, None, size, (), "scale_0_1")


def load_registry() -> tuple[dict[str, ModelSpec], str | None]:
    """Load model metadata without importing TensorFlow."""
    registry = {name: _default_spec(name) for name in ARCHITECTURES}
    if not MANIFEST_PATH.exists():
        return registry, "Awaiting models/model_manifest.json and trained model files"

    try:
        payload = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        entries = payload.get("models", [])
        if not isinstance(entries, list):
            raise ValueError("'models' must be a list")
        for entry in entries:
            name = str(entry["name"])
            if name not in registry:
                continue
            raw_size = entry.get("input_size", registry[name].input_size)
            if not isinstance(raw_size, list) or len(raw_size) != 2:
                raise ValueError(f"{name}: input_size must contain [width, height]")
            path = (MODELS_DIR / str(entry["path"])).resolve()
            if MODELS_DIR.resolve() not in path.parents:
                raise ValueError(f"{name}: model path must remain inside models/")
            classes = tuple(str(value) for value in entry.get("class_names", []))
            registry[name] = ModelSpec(
                name=name,
                path=path,
                input_size=(int(raw_size[0]), int(raw_size[1])),
                class_names=classes,
                preprocessing=str(entry.get("preprocessing", "scale_0_1")),
            )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return registry, f"Invalid model manifest: {exc}"
    return registry, None


def prepare_preview(image: Image.Image, size: tuple[int, int]) -> Image.Image:
    """Apply the same deterministic crop and resize used before inference."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    return ImageOps.fit(rgb, size, method=Image.Resampling.LANCZOS, centering=(0.5, 0.5))


def _preprocess(image: Image.Image, spec: ModelSpec) -> np.ndarray:
    pixels = np.asarray(prepare_preview(image, spec.input_size), dtype=np.float32)
    if spec.preprocessing == "scale_0_1":
        pixels /= 255.0
    elif spec.preprocessing == "scale_minus1_1":
        pixels = (pixels / 127.5) - 1.0
    elif spec.preprocessing == "none":
        pass
    else:
        raise InferenceUnavailable(
            f"Unsupported preprocessing '{spec.preprocessing}'. Use scale_0_1, scale_minus1_1, or none."
        )
    return np.expand_dims(pixels, axis=0)


@lru_cache(maxsize=4)
def _load_keras_model(path: str) -> Any:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise InferenceUnavailable(
            "TensorFlow is not installed. Install requirements-model.txt before loading Keras artifacts."
        ) from exc
    try:
        return tf.keras.models.load_model(path, compile=False)
    except Exception as exc:
        raise InferenceUnavailable(f"The Keras model could not be loaded: {exc}") from exc


def _as_probabilities(raw: np.ndarray, class_count: int) -> np.ndarray:
    values = np.asarray(raw, dtype=np.float64).reshape(-1)
    if values.size == 1 and class_count == 2:
        positive = float(np.clip(values[0], 0.0, 1.0))
        return np.array([1.0 - positive, positive])
    if values.size != class_count:
        raise InferenceUnavailable(
            f"Model returned {values.size} values for {class_count} configured classes."
        )
    if np.any(values < 0) or not np.isclose(values.sum(), 1.0, atol=1e-3):
        shifted = values - values.max()
        exponent = np.exp(shifted)
        values = exponent / exponent.sum()
    return values


def predict(image: Image.Image, spec: ModelSpec) -> Prediction:
    """Run one verified model prediction from a manifest-backed specification."""
    if not spec.artifact_ready:
        raise InferenceUnavailable(f"No trained artifact is connected for {spec.name}.")
    if len(spec.class_names) < 2:
        raise InferenceUnavailable(f"{spec.name} requires at least two class_names in the manifest.")

    batch = _preprocess(image, spec)
    model = _load_keras_model(str(spec.path))
    started = time.perf_counter()
    raw = model.predict(batch, verbose=0)
    elapsed_ms = (time.perf_counter() - started) * 1000
    probabilities = _as_probabilities(raw, len(spec.class_names))
    best = int(np.argmax(probabilities))
    return Prediction(
        label=spec.class_names[best],
        confidence=float(probabilities[best]),
        inference_ms=elapsed_ms,
        probabilities=dict(zip(spec.class_names, probabilities.tolist(), strict=True)),
    )
