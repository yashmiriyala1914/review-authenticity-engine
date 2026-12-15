"""Shared Streamlit-cached DistilBERT runtime."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import streamlit as st

from .. import model as clf
from ..config import HF_MODEL_REVISION, LOCAL_MODEL_ID, MODEL_ID


@dataclass(frozen=True)
class ModelRuntime:
    model_id: str
    resolved_model_id: str
    model_source: str
    calibration_source: str
    revision: str
    tokenizer: object
    model: object
    temperature: float
    max_length: int
    predict: Callable[[Sequence[str]], np.ndarray]
    cache_key: str
    calibration_mode: str = "explicit"

    def score_fake_probabilities(self, texts: Sequence[str]) -> np.ndarray:
        probabilities = np.asarray(self.predict(list(texts)), dtype=float)
        return probabilities[:, 1]


def local_model_fingerprint() -> str:
    path = Path(LOCAL_MODEL_ID)
    if not path.is_dir():
        return "missing"
    parts = []
    for name in ("config.json", "calibration.json", "model.safetensors", "tokenizer.json"):
        artifact = path / name
        if not artifact.is_file():
            parts.append(f"{name}:missing")
            continue
        stat = artifact.stat()
        if name == "model.safetensors":
            parts.append(f"{name}:{stat.st_size}:{stat.st_mtime_ns}")
            continue
        digest = hashlib.sha256()
        with artifact.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        parts.append(f"{name}:{digest.hexdigest()}")
    return "|".join(parts)


def model_configuration_key(
    model_id: str,
    revision: str = HF_MODEL_REVISION,
) -> str:
    """Return a cache key that changes for local model/config replacements."""
    path = Path(model_id)
    if not path.is_dir():
        local_parts = local_model_fingerprint()
        return f"{model_id}|revision:{revision}|fallback:{local_parts}"
    parts = [model_id, f"revision:{revision}"]
    for name in ("config.json", "calibration.json", "model.safetensors", "tokenizer.json"):
        artifact = path / name
        if artifact.is_file():
            stat = artifact.stat()
            digest = hashlib.sha256()
            if name == "model.safetensors":
                fingerprint = f"{stat.st_size}:{stat.st_mtime_ns}"
            else:
                with artifact.open("rb") as handle:
                    for block in iter(lambda: handle.read(1024 * 1024), b""):
                        digest.update(block)
                fingerprint = digest.hexdigest()
            parts.append(f"{name}:{fingerprint}")
    return "|".join(parts)


def runtime_cache_key(
    model_id: str = MODEL_ID,
    revision: str = HF_MODEL_REVISION,
) -> str:
    return model_configuration_key(model_id, revision)


@st.cache_resource(show_spinner=False)
def _cached_model_runtime(
    model_id: str,
    revision: str,
    configuration_key: str,
) -> ModelRuntime:
    bundle = clf.load_model_bundle(model_id, revision)
    predict = clf.make_predict_fn(
        bundle.tokenizer,
        bundle.model,
        batch_size=32,
        temperature=bundle.temperature,
        max_length=bundle.max_length,
    )
    return ModelRuntime(
        model_id=model_id,
        resolved_model_id=bundle.resolved_model_id,
        model_source=bundle.model_source,
        calibration_source=bundle.calibration_source,
        revision=bundle.revision,
        tokenizer=bundle.tokenizer,
        model=bundle.model,
        temperature=bundle.temperature,
        max_length=bundle.max_length,
        predict=predict,
        cache_key=f"{model_id}|revision:{revision}|config:{configuration_key}",
        calibration_mode=getattr(bundle, "calibration_mode", "explicit"),
    )


def get_model_runtime(
    model_id: str = MODEL_ID,
    revision: str = HF_MODEL_REVISION,
) -> ModelRuntime:
    """Get or create the single cached runtime for the effective model ID."""
    key = model_configuration_key(model_id, revision)
    return _cached_model_runtime(model_id, revision, key)
