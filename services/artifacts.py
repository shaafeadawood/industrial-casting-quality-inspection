"""Validated readers for exported evaluation and literature artifacts."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"

METRIC_COLUMNS = ["model", "accuracy", "precision", "recall", "f1_score"]
OPTIONAL_METRIC_COLUMNS = ["validation_accuracy", "parameters", "inference_ms", "false_negatives"]
BENCHMARK_COLUMNS = ["source", "year", "model", "dataset", "result_type"]
BENCHMARK_METRICS = ["accuracy", "precision", "recall", "f1_score"]


@dataclass(frozen=True)
class ArtifactResult:
    """A loaded artifact plus an actionable validation message."""

    data: Any | None
    error: str | None = None

    @property
    def ready(self) -> bool:
        return self.data is not None and self.error is None


def _read_csv(path: Path) -> ArtifactResult:
    if not path.exists():
        return ArtifactResult(None, f"Awaiting {path.name}")
    try:
        return ArtifactResult(pd.read_csv(path))
    except Exception as exc:  # malformed external artifact
        return ArtifactResult(None, f"Could not read {path.name}: {exc}")


def load_model_metrics() -> ArtifactResult:
    """Read and validate measured model metrics."""
    result = _read_csv(ARTIFACTS_DIR / "model_metrics.csv")
    if not result.ready:
        return result

    frame = result.data.copy()
    missing = [column for column in METRIC_COLUMNS if column not in frame.columns]
    if missing:
        return ArtifactResult(None, f"model_metrics.csv is missing: {', '.join(missing)}")

    numeric = [column for column in METRIC_COLUMNS[1:] + OPTIONAL_METRIC_COLUMNS if column in frame.columns]
    for column in numeric:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame[METRIC_COLUMNS[1:]].isna().all(axis=None):
        return ArtifactResult(None, "model_metrics.csv does not contain valid measured metric values")
    return ArtifactResult(frame)


def load_confusion_matrices() -> ArtifactResult:
    """Read confusion matrices keyed by architecture name."""
    path = ARTIFACTS_DIR / "confusion_matrices.json"
    if not path.exists():
        return ArtifactResult(None, "Awaiting confusion_matrices.json")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return ArtifactResult(None, f"Could not read confusion_matrices.json: {exc}")

    if not isinstance(payload, dict) or not payload:
        return ArtifactResult(None, "confusion_matrices.json must contain an object keyed by model name")
    for name, entry in payload.items():
        if not isinstance(entry, dict) or not {"labels", "matrix"}.issubset(entry):
            return ArtifactResult(None, f"Confusion matrix '{name}' requires labels and matrix")
        labels, matrix = entry["labels"], entry["matrix"]
        if not isinstance(labels, list) or not isinstance(matrix, list) or len(matrix) != len(labels):
            return ArtifactResult(None, f"Confusion matrix '{name}' has inconsistent dimensions")
        if any(not isinstance(row, list) or len(row) != len(labels) for row in matrix):
            return ArtifactResult(None, f"Confusion matrix '{name}' has inconsistent row dimensions")
    return ArtifactResult(payload)


def load_research_benchmarks() -> ArtifactResult:
    """Read verified literature and experimental comparison rows."""
    result = _read_csv(ARTIFACTS_DIR / "research_benchmarks.csv")
    if not result.ready:
        return result
    frame = result.data.copy()
    missing = [column for column in BENCHMARK_COLUMNS if column not in frame.columns]
    if missing:
        return ArtifactResult(None, f"research_benchmarks.csv is missing: {', '.join(missing)}")
    present_metrics = [metric for metric in BENCHMARK_METRICS if metric in frame.columns]
    if not present_metrics:
        return ArtifactResult(None, "research_benchmarks.csv requires at least one metric column")
    for metric in present_metrics:
        frame[metric] = pd.to_numeric(frame[metric], errors="coerce")
    valid_types = {"literature", "experiment"}
    invalid_types = set(frame["result_type"].dropna().astype(str).str.lower()) - valid_types
    if invalid_types:
        return ArtifactResult(None, "result_type must be either 'literature' or 'experiment'")
    frame["result_type"] = frame["result_type"].astype(str).str.lower()
    return ArtifactResult(frame)
