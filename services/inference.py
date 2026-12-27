"""Artifact-aware Keras inference with a safe Lambda-model fallback."""

from __future__ import annotations

import json
import time
import zipfile
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
MANIFEST_PATH = MODELS_DIR / "model_manifest.json"
ARCHITECTURES = ("Basic CNN", "Improved CNN", "MobileNetV2", "EfficientNetB0")


@dataclass(frozen=True)
class ModelSpec:
    name: str
    path: Path | None
    weights_path: Path | None
    input_size: tuple[int, int]
    class_names: tuple[str, ...]
    color_mode: str
    preprocessing: str
    resize_mode: str
    threshold: float
    loader: str
    parameters: int | None
    active: bool = False

    @property
    def artifact_ready(self) -> bool:
        return bool(
            (self.path is not None and self.path.exists())
            or (self.weights_path is not None and self.weights_path.exists())
        )


@dataclass(frozen=True)
class Prediction:
    label: str
    confidence: float
    inference_ms: float
    probabilities: dict[str, float]


class InferenceUnavailable(RuntimeError):
    """Raised when model integration is incomplete or invalid."""


def _default_spec(name: str) -> ModelSpec:
    size = (224, 224) if name in {"MobileNetV2", "EfficientNetB0"} else (128, 128)
    return ModelSpec(name, None, None, size, (), "rgb", "scale_0_1", "stretch", 0.5, "keras", None)


def _inside_models(filename: str, model_name: str) -> Path:
    path = (MODELS_DIR / filename).resolve()
    if MODELS_DIR.resolve() not in path.parents:
        raise ValueError(f"{model_name}: artifact path must remain inside models/")
    return path


def _read_model_info(filename: str) -> dict[str, Any]:
    path = _inside_models(filename, "model_info")
    payload = json.loads(path.read_text(encoding="utf-8"))
    required = {"model", "image_size", "color_mode", "classes", "threshold", "parameters"}
    missing = required - payload.keys()
    if missing:
        raise ValueError(f"model_info.json is missing: {', '.join(sorted(missing))}")
    return payload


def load_registry() -> tuple[dict[str, ModelSpec], str | None]:
    """Build the registry with the active architecture sourced from model_info.json."""
    registry = {name: _default_spec(name) for name in ARCHITECTURES}
    if not MANIFEST_PATH.exists():
        return registry, "Awaiting models/model_manifest.json and trained model files"

    try:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        entries = manifest.get("models", [])
        if not isinstance(entries, list):
            raise ValueError("'models' must be a list")
        info = _read_model_info(str(manifest.get("model_info", "model_info.json")))
        active_name = str(info["model"])
        if active_name not in registry:
            raise ValueError(f"Unsupported selected architecture: {active_name}")

        matching_entry = next(
            (entry for entry in entries if str(entry.get("name")) == active_name),
            None,
        )
        if matching_entry is None:
            raise ValueError(f"No manifest entry matches selected model '{active_name}'")

        raw_size = info["image_size"]
        classes = info["classes"]
        if not isinstance(raw_size, list) or len(raw_size) != 2:
            raise ValueError("model_info image_size must contain [width, height]")
        if not isinstance(classes, list) or len(classes) < 2:
            raise ValueError("model_info classes must contain at least two labels")

        checks = {
            "input_size": raw_size,
            "color_mode": info["color_mode"],
            "class_names": classes,
            "threshold": info["threshold"],
            "parameters": info["parameters"],
        }
        for key, expected in checks.items():
            if key in matching_entry and matching_entry[key] != expected:
                raise ValueError(f"Manifest {key} does not match model_info.json")

        model_path = _inside_models(str(matching_entry["path"]), active_name)
        weights_value = matching_entry.get("weights_path")
        weights_path = _inside_models(str(weights_value), active_name) if weights_value else None
        registry[active_name] = ModelSpec(
            name=active_name,
            path=model_path,
            weights_path=weights_path,
            input_size=(int(raw_size[0]), int(raw_size[1])),
            class_names=tuple(str(value) for value in classes),
            color_mode=str(info["color_mode"]),
            preprocessing=str(matching_entry.get("preprocessing", "scale_0_1")),
            resize_mode=str(matching_entry.get("resize_mode", "stretch")),
            threshold=float(info["threshold"]),
            loader=str(matching_entry.get("loader", "keras")),
            parameters=int(info["parameters"]),
            active=True,
        )
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as exc:
        return registry, f"Invalid model configuration: {exc}"
    return registry, None


def prepare_preview(
    image: Image.Image,
    size: tuple[int, int],
    color_mode: str = "rgb",
    resize_mode: str = "stretch",
) -> Image.Image:
    """Reproduce the notebook image conversion and resize contract."""
    mode = "L" if color_mode == "grayscale" else "RGB"
    converted = image.convert(mode)
    if resize_mode != "stretch":
        raise InferenceUnavailable(f"Unsupported resize mode '{resize_mode}'.")
    return converted.resize(size)


def _preprocess(image: Image.Image, spec: ModelSpec) -> np.ndarray:
    preview = prepare_preview(image, spec.input_size, spec.color_mode, spec.resize_mode)
    pixels = np.asarray(preview, dtype=np.float32)
    if spec.color_mode == "grayscale":
        pixels = np.expand_dims(pixels, axis=-1)
    if spec.preprocessing == "scale_0_1":
        pixels /= 255.0
    elif spec.preprocessing == "scale_minus1_1":
        pixels = (pixels / 127.5) - 1.0
    elif spec.preprocessing != "none":
        raise InferenceUnavailable(
            f"Unsupported preprocessing '{spec.preprocessing}'. Use scale_0_1, scale_minus1_1, or none."
        )
    return np.expand_dims(pixels, axis=0)


def _build_efficientnet_b0_grayscale(tf: Any, size: tuple[int, int], archive_path: Path) -> Any:
    """Reconstruct the notebook model from its safe backbone configuration."""

    def grayscale_to_rgb(inputs: Any) -> Any:
        return tf.image.grayscale_to_rgb(inputs)

    def restore_pixel_range(inputs: Any) -> Any:
        return inputs * 255.0

    try:
        with zipfile.ZipFile(archive_path) as archive:
            config = json.loads(archive.read("config.json"))
        base_config = next(
            layer
            for layer in config["config"]["layers"]
            if layer.get("config", {}).get("name") == "efficientnetb0"
        )
        base = tf.keras.utils.deserialize_keras_object(base_config, safe_mode=True)
    except (OSError, KeyError, StopIteration, zipfile.BadZipFile, json.JSONDecodeError) as exc:
        raise InferenceUnavailable(f"Could not read the serialized EfficientNetB0 configuration: {exc}") from exc
    return tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(size[1], size[0], 1)),
            tf.keras.layers.Lambda(grayscale_to_rgb),
            tf.keras.layers.Lambda(restore_pixel_range),
            base,
            tf.keras.layers.GlobalAveragePooling2D(),
            tf.keras.layers.Dense(64, activation="relu"),
            tf.keras.layers.Dropout(0.3),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )


def _validate_model(model: Any, parameters: int | None) -> Any:
    if parameters is not None and int(model.count_params()) != parameters:
        raise InferenceUnavailable(
            f"Reconstructed model has {model.count_params()} parameters; expected {parameters}."
        )
    return model


@lru_cache(maxsize=4)
def _load_keras_model(
    path: str,
    weights_path: str,
    loader: str,
    input_size: tuple[int, int],
    parameters: int | None,
) -> Any:
    try:
        import tensorflow as tf
    except ImportError as exc:
        raise InferenceUnavailable(
            "TensorFlow is not installed. Install the pinned packages in requirements.txt before loading Keras artifacts."
        ) from exc

    load_error: Exception | None = None
    if path and Path(path).exists():
        try:
            model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
            return _validate_model(model, parameters)
        except Exception as exc:
            load_error = exc

    if loader == "efficientnet_b0_grayscale" and weights_path and Path(weights_path).exists():
        try:
            model = _build_efficientnet_b0_grayscale(tf, input_size, Path(path))
            model.load_weights(weights_path)
            return _validate_model(model, parameters)
        except Exception as exc:
            raise InferenceUnavailable(f"Safe EfficientNetB0 reconstruction failed: {exc}") from exc

    detail = f": {load_error}" if load_error else ""
    raise InferenceUnavailable(f"The Keras model could not be loaded safely{detail}")


def _as_probabilities(raw: np.ndarray, class_count: int, threshold: float) -> tuple[np.ndarray, int]:
    values = np.asarray(raw, dtype=np.float64).reshape(-1)
    if values.size == 1 and class_count == 2:
        positive = float(np.clip(values[0], 0.0, 1.0))
        probabilities = np.array([1.0 - positive, positive])
        return probabilities, int(positive >= threshold)
    if values.size != class_count:
        raise InferenceUnavailable(f"Model returned {values.size} values for {class_count} configured classes.")
    if np.any(values < 0) or not np.isclose(values.sum(), 1.0, atol=1e-3):
        shifted = values - values.max()
        exponent = np.exp(shifted)
        values = exponent / exponent.sum()
    return values, int(np.argmax(values))


def predict(image: Image.Image, spec: ModelSpec) -> Prediction:
    """Run one prediction using the notebook-verified preprocessing contract."""
    if not spec.artifact_ready:
        raise InferenceUnavailable(f"No trained artifact is connected for {spec.name}.")
    if len(spec.class_names) < 2:
        raise InferenceUnavailable(f"{spec.name} requires at least two configured classes.")

    batch = _preprocess(image, spec)
    model = _load_keras_model(
        str(spec.path or ""),
        str(spec.weights_path or ""),
        spec.loader,
        spec.input_size,
        spec.parameters,
    )
    started = time.perf_counter()
    raw = model.predict(batch, verbose=0)
    elapsed_ms = (time.perf_counter() - started) * 1000
    probabilities, best = _as_probabilities(raw, len(spec.class_names), spec.threshold)
    return Prediction(
        label=spec.class_names[best],
        confidence=float(probabilities[best]),
        inference_ms=elapsed_ms,
        probabilities=dict(zip(spec.class_names, probabilities.tolist(), strict=True)),
    )
