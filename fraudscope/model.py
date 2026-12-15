"""Text classifier: loading, batched inference and SHAP explanations.

torch, transformers and shap are imported lazily so the rest of the package
(and the test suite) works without them.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import (
    HF_MODEL_ID,
    HF_MODEL_REVISION,
    LOCAL_MODEL_ID,
    MAX_LENGTH,
    UNCERTAIN_HIGH,
    UNCERTAIN_LOW,
)


@dataclass(frozen=True)
class Verdict:
    label: str  # "fake", "genuine" or "uncertain"
    headline: str
    fake_probability: float


@dataclass(frozen=True)
class ModelBundle:
    model_id: str
    resolved_model_id: str
    model_source: str
    calibration_source: str
    revision: str
    tokenizer: object
    model: object
    temperature: float
    max_length: int
    calibration_mode: str = "explicit"


def load_model(model_id: str = HF_MODEL_ID, revision: str = HF_MODEL_REVISION):
    """Standalone weight loader; inference should prefer load_model_bundle()."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    local_path = Path(model_id)
    kwargs = {"local_files_only": True} if local_path.is_dir() else {"revision": revision}
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, **kwargs)
        model = AutoModelForSequenceClassification.from_pretrained(model_id, **kwargs)
    except Exception as exc:
        if model_id == HF_MODEL_ID:
            tokenizer = AutoTokenizer.from_pretrained(
                LOCAL_MODEL_ID,
                local_files_only=True,
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                LOCAL_MODEL_ID,
                local_files_only=True,
            )
        else:
            raise RuntimeError(
                f"could not load model '{model_id}' at revision '{revision}': {exc}"
            ) from exc

    model.eval()
    return tokenizer, model


def validate_calibration(temperature: float, max_length: int) -> tuple[float, int]:
    """Validate calibrated inference settings for a production model bundle."""
    temperature = float(temperature)
    max_length = int(max_length)
    if not np.isfinite(temperature) or temperature <= 0:
        raise RuntimeError("invalid calibration temperature: expected a finite value greater than 0")
    if max_length <= 0:
        raise RuntimeError("invalid calibration max_length: expected a positive integer")
    return temperature, max_length


def load_calibration(
    model_id: str = HF_MODEL_ID,
    revision: str = HF_MODEL_REVISION,
    *,
    allow_default_calibration: bool = False,
) -> tuple[float, int]:
    """Standalone calibration loader; inference should prefer load_model_bundle()."""
    import json
    local_path = Path(model_id)
    if local_path.is_dir():
        cal_path = local_path / "calibration.json"
    else:
        try:
            return _load_hosted_calibration(model_id, revision)
        except Exception as exc:
            if model_id == HF_MODEL_ID:
                cal_path = Path(LOCAL_MODEL_ID) / "calibration.json"
            else:
                if allow_default_calibration:
                    return validate_calibration(1.0, MAX_LENGTH)
                raise RuntimeError(
                    f"could not load calibration for model '{model_id}' "
                    f"at revision '{revision}': {exc}"
                ) from exc
    if not cal_path.is_file():
        if allow_default_calibration:
            return validate_calibration(1.0, MAX_LENGTH)
        raise RuntimeError(
            f"calibration.json is missing for model '{model_id}' "
            "(legacy callers must set allow_default_calibration=True)"
        )
    try:
        data = json.loads(cal_path.read_text(encoding="utf-8"))
        return validate_calibration(
            data.get("temperature"),
            data.get("max_length"),
        )
    except (json.JSONDecodeError, TypeError, ValueError, KeyError) as exc:
        raise RuntimeError(
            f"invalid calibration.json for model '{model_id}'"
        ) from exc


def _load_hosted_calibration(model_id: str, revision: str) -> tuple[float, int]:
    import json

    from huggingface_hub import hf_hub_download

    cal_path = hf_hub_download(
        repo_id=model_id,
        filename="calibration.json",
        revision=revision,
    )
    try:
        data = json.loads(Path(cal_path).read_text(encoding="utf-8"))
        return validate_calibration(
            data.get("temperature"),
            data.get("max_length"),
        )
    except (json.JSONDecodeError, TypeError, ValueError, KeyError) as exc:
        raise RuntimeError(
            f"invalid hosted calibration.json for model '{model_id}'"
        ) from exc


def load_model_bundle(
    model_id: str = HF_MODEL_ID,
    revision: str = HF_MODEL_REVISION,
    *,
    allow_default_calibration: bool = False,
) -> ModelBundle:
    """Load weights, tokenizer and calibration as one complete runtime bundle."""
    local_path = Path(model_id)
    if local_path.is_dir():
        try:
            tokenizer, model = load_model(model_id, revision)
            temperature, max_length = load_calibration(
                model_id,
                revision,
                allow_default_calibration=allow_default_calibration,
            )
            model.eval()
            return ModelBundle(
                model_id=model_id,
                resolved_model_id=model_id,
                model_source="local",
                calibration_source="local",
                revision=revision,
                tokenizer=tokenizer,
                model=model,
                temperature=temperature,
                max_length=max_length,
                calibration_mode=(
                    "default_opt_in"
                    if allow_default_calibration
                    and not (local_path / "calibration.json").is_file()
                    else "explicit"
                ),
            )
        except Exception as exc:
            raise RuntimeError(
                f"could not load complete local model bundle '{model_id}': {exc}"
            ) from exc

    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
        model = AutoModelForSequenceClassification.from_pretrained(
            model_id,
            revision=revision,
        )
    except Exception as exc:
        if model_id != HF_MODEL_ID:
            raise RuntimeError(
                f"could not load remote model '{model_id}' at revision '{revision}': {exc}"
            ) from exc

        return _load_local_bundle(
            revision,
            allow_default_calibration=allow_default_calibration,
        )

    try:
        temperature, max_length = _load_hosted_calibration(model_id, revision)
    except Exception as exc:
        if model_id == HF_MODEL_ID:
            return _load_local_bundle(
                revision,
                allow_default_calibration=allow_default_calibration,
            )
        if allow_default_calibration:
            temperature, max_length = validate_calibration(1.0, MAX_LENGTH)
            calibration_mode = "default_opt_in"
        else:
            raise RuntimeError(
                f"could not load remote calibration '{model_id}' "
                f"at revision '{revision}': {exc}"
            ) from exc

    model.eval()
    return ModelBundle(
        model_id=model_id,
        resolved_model_id=model_id,
        model_source="hosted",
        calibration_source="hosted",
        revision=revision,
        tokenizer=tokenizer,
        model=model,
        temperature=temperature,
        max_length=max_length,
        calibration_mode=locals().get("calibration_mode", "explicit"),
    )


def _load_local_bundle(
    revision: str,
    *,
    allow_default_calibration: bool = False,
) -> ModelBundle:
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        LOCAL_MODEL_ID,
        local_files_only=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        LOCAL_MODEL_ID,
        local_files_only=True,
    )
    model.eval()
    temperature, max_length = load_calibration(
        LOCAL_MODEL_ID,
        revision,
        allow_default_calibration=allow_default_calibration,
    )
    calibration_mode = (
        "default_opt_in"
        if allow_default_calibration
        and not (Path(LOCAL_MODEL_ID) / "calibration.json").is_file()
        else "explicit"
    )
    return ModelBundle(
        model_id=HF_MODEL_ID,
        resolved_model_id=LOCAL_MODEL_ID,
        model_source="local_fallback",
        calibration_source="local",
        revision=revision,
        tokenizer=tokenizer,
        model=model,
        temperature=temperature,
        max_length=max_length,
        calibration_mode=calibration_mode,
    )

def make_predict_fn(
    tokenizer,
    model,
    batch_size: int = 32,
    temperature: float = 1.0,
    max_length: int = MAX_LENGTH,
) -> Callable[[Sequence[str]], np.ndarray]:
    """Return f(texts) -> array of shape (n, 2) with [p_genuine, p_fake]."""
    import torch

    def predict(texts: Sequence[str]) -> np.ndarray:
        texts = [str(t) for t in texts]
        out = []
        for start in range(0, len(texts), batch_size):
            enc = tokenizer(
                texts[start : start + batch_size],
                truncation=True,
                padding=True,
                max_length=max_length,
                return_tensors="pt",
            )
            with torch.no_grad():
                logits = model(**enc).logits / temperature
            out.append(torch.softmax(logits, dim=-1).numpy())
        return np.concatenate(out) if out else np.zeros((0, 2))

    return predict


def score_fake_probabilities(
    texts: Sequence[str],
    model_id: str = HF_MODEL_ID,
    batch_size: int = 32,
    allow_default_calibration: bool = False,
) -> np.ndarray:
    """Score texts with a local or remote classifier without changing graph inputs."""
    from .config import HF_MODEL_REVISION

    bundle = load_model_bundle(
        model_id,
        HF_MODEL_REVISION,
        allow_default_calibration=allow_default_calibration,
    )
    predict = make_predict_fn(
        bundle.tokenizer,
        bundle.model,
        batch_size=batch_size,
        temperature=bundle.temperature,
        max_length=bundle.max_length,
    )
    probabilities = predict(texts)
    return probabilities[:, 1]


def make_explainer(predict_fn, tokenizer):
    import shap

    return shap.Explainer(predict_fn, shap.maskers.Text(tokenizer), output_names=["genuine", "fake"])


def explain_html(explainer, text: str, max_evals: int = 300) -> str:
    """Token attributions toward the 'fake' class, rendered as HTML by SHAP."""
    import shap

    values = explainer([text], max_evals=max_evals)
    return shap.plots.text(values[0, :, 1], display=False)


def explain_tokens(explainer, text: str, max_evals: int = 300) -> tuple[list[tuple[str, float]], float]:
    """Return ([(token, attribution toward 'fake')], base value).

    Tokens keep their trailing whitespace, so joining them reproduces the text.
    """
    values = explainer([text], max_evals=max_evals)
    tokens = [str(t) for t in values.data[0]]
    attributions = [float(v) for v in values.values[0][:, 1]]
    base = float(np.asarray(values.base_values[0])[1])
    return list(zip(tokens, attributions, strict=False)), base


def verdict_for(fake_probability: float) -> Verdict:
    p = float(fake_probability)
    if p >= UNCERTAIN_HIGH:
        return Verdict("fake", "Likely synthetic", p)
    if p <= UNCERTAIN_LOW:
        return Verdict("genuine", "Likely genuine", p)
    return Verdict("uncertain", "Uncertain: needs human review", p)
