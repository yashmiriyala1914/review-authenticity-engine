"""Evaluate distilbert_v2 on an authorized external evaluation CSV."""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fraudscope.config import HF_MODEL_REVISION, MODEL_ID, RESULTS_DIR  # noqa: E402
from fraudscope.external_datasets import (  # noqa: E402
    ExternalDatasetValidationError,
    load_external_dataset,
)
from fraudscope.metrics import (  # noqa: E402
    binary_report,
    reliability_curve,
)
from fraudscope.model import load_model_bundle, make_predict_fn  # noqa: E402

PredictFn = Callable[[list[str]], np.ndarray]


def parse_label_mapping(entries: list[str]) -> dict[str, int]:
    """Parse --label-map KEY=VALUE mappings supplied by the caller."""
    if not entries:
        raise ExternalDatasetValidationError(
            "at least one --label-map key=value pair is required"
        )
    mapping: dict[str, int] = {}
    for entry in entries:
        if "=" not in entry:
            raise ExternalDatasetValidationError(
                f"invalid label mapping '{entry}'; expected key=0 or key=1"
            )
        key, value = entry.rsplit("=", 1)
        key = key.strip()
        value = value.strip()
        if not key:
            raise ExternalDatasetValidationError("label mapping keys cannot be empty")
        if value not in ("0", "1"):
            raise ExternalDatasetValidationError(
                f"invalid label mapping '{entry}'; value must be 0 or 1"
            )
        mapping[key] = int(value)
    return mapping


def _metric_or_none(value: float) -> float | None:
    return None if not np.isfinite(value) else float(value)


def refined_binary_metrics(
    y_true: np.ndarray,
    scores: np.ndarray,
    threshold: float,
) -> dict[str, Any]:
    """Use binary_report while marking unavailable rates instead of returning 0."""
    report = binary_report(y_true, scores, threshold=threshold)
    positive_count = int(np.sum(y_true == 1))
    negative_count = int(np.sum(y_true == 0))
    pred = scores >= threshold
    tp = int(np.sum(pred & (y_true == 1)))
    fp = int(np.sum(pred & (y_true == 0)))
    fn = int(np.sum(~pred & (y_true == 1)))
    tn = int(np.sum(~pred & (y_true == 0)))

    metrics: dict[str, Any] = {
        "n": int(len(y_true)),
        "positives": positive_count,
        "genuines": negative_count,
        "accuracy": _metric_or_none(report["accuracy"]),
        "precision": (
            float(tp / (tp + fp))
            if tp + fp
            else None
        ),
        "recall": float(tp / (tp + fn)) if positive_count else None,
        "f1": (
            _metric_or_none(report["f1"])
            if positive_count and (tp + fp)
            else None
        ),
        "fpr": float(fp / (fp + tn)) if negative_count else None,
        "roc_auc": _metric_or_none(report["roc_auc"]),
        "pr_auc": (
            _metric_or_none(report["pr_auc"])
            if positive_count and negative_count
            else None
        ),
        "ece": _metric_or_none(report["ece"]),
        "brier": _metric_or_none(report["brier"]),
        "recall_at_0.01_fpr": (
            _metric_or_none(report["recall_at_0.01_fpr"])
            if positive_count and negative_count
            else None
        ),
        "threshold_at_0.01_fpr": (
            _metric_or_none(report["threshold_at_fpr"])
            if positive_count and negative_count
            else None
        ),
    }
    return metrics


def evaluate_external_frame(
    frame: pd.DataFrame,
    predict_fn: PredictFn,
    threshold: float = 0.5,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Score a prepared external frame. Labels are never passed to predict_fn."""
    if not 0.0 <= threshold <= 1.0:
        raise ExternalDatasetValidationError(
            "prediction threshold must be between 0 and 1"
        )
    if "text" not in frame.columns or "label" not in frame.columns:
        raise ExternalDatasetValidationError(
            "prepared external frame requires text and label columns"
        )

    frame = frame.copy()
    text_values = frame["text"].fillna("").astype(str).str.strip()
    scorable = text_values.ne("")
    p_fake = pd.Series(np.nan, index=frame.index, dtype=float)
    p_genuine = pd.Series(np.nan, index=frame.index, dtype=float)

    texts = text_values[scorable].tolist()
    if texts:
        probabilities = np.asarray(predict_fn(texts), dtype=float)
        if probabilities.ndim == 2:
            if probabilities.shape[1] < 2:
                raise ExternalDatasetValidationError(
                    "model output must contain genuine and fake probabilities"
                )
            scored_fake = probabilities[:, 1]
            scored_genuine = probabilities[:, 0]
        elif probabilities.ndim == 1:
            scored_fake = probabilities
            scored_genuine = 1.0 - probabilities
        else:
            raise ExternalDatasetValidationError(
                "model returned an invalid probability array"
            )
        if len(scored_fake) != int(scorable.sum()):
            raise ExternalDatasetValidationError(
                "model returned one probability per review"
            )
        if not np.isfinite(scored_fake).all() or not np.isfinite(scored_genuine).all():
            raise ExternalDatasetValidationError(
                "model returned missing or non-finite probabilities"
            )
        scored_fake = np.clip(scored_fake, 0.0, 1.0)
        scored_genuine = np.clip(scored_genuine, 0.0, 1.0)
        p_fake.loc[scorable] = scored_fake
        p_genuine.loc[scorable] = scored_genuine

    predictions = frame.copy()
    predictions["p_fake"] = p_fake
    predictions["p_genuine"] = p_genuine
    predictions["predicted_label"] = pd.NA
    predictions.loc[scorable, "predicted_label"] = np.where(
        p_fake.loc[scorable].to_numpy() >= threshold,
        "fake",
        "genuine",
    )
    predictions["ground_truth_label"] = predictions["label"].astype(int)
    predictions["prediction_available"] = scorable

    valid = scorable & p_fake.notna()
    y_true = predictions.loc[valid, "label"].to_numpy(dtype=int)
    scores = p_fake.loc[valid].to_numpy(dtype=float)
    metrics = refined_binary_metrics(y_true, scores, threshold)
    metrics["reliability"] = reliability_curve(y_true, scores) if len(y_true) else []

    prediction_count_fake = int(
        (predictions["predicted_label"].astype("string") == "fake").sum()
    )
    prediction_count_genuine = int(
        (predictions["predicted_label"].astype("string") == "genuine").sum()
    )

    evaluation = {
        "threshold": float(threshold),
        "metrics": metrics,
        "prediction_counts": {
            "fake": prediction_count_fake,
            "genuine": prediction_count_genuine,
            "unavailable": int((~scorable).sum()),
        },
        "evaluated_reviews": int(valid.sum()),
        "missing_text_skipped": int((~scorable).sum()),
    }
    return evaluation, predictions


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate distilbert_v2 on an authorized external CSV."
    )
    parser.add_argument("--input", required=True, help="External evaluation CSV path")
    parser.add_argument(
        "--label-map",
        action="append",
        required=True,
        metavar="KEY=0|1",
        help="Explicit mapping from external label values to genuine=0/fake=1",
    )
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--model", default=MODEL_ID)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--allow-default-calibration",
        action="store_true",
        help="legacy opt-in; use default temperature 1.0 and max_length 256",
    )
    parser.add_argument("--text-column")
    parser.add_argument("--user-column")
    parser.add_argument("--product-column")
    parser.add_argument("--timestamp-column")
    parser.add_argument("--rating-column")
    parser.add_argument("--label-column")
    parser.add_argument(
        "--report",
        default=str(RESULTS_DIR / "external_eval.json"),
    )
    parser.add_argument(
        "--predictions",
        default=str(RESULTS_DIR / "external_predictions.csv"),
    )
    args = parser.parse_args()

    if not 0.0 <= args.threshold <= 1.0:
        parser.error("--threshold must be between 0 and 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be at least 1")

    try:
        label_mapping = parse_label_mapping(args.label_map)
        loaded = load_external_dataset(
            args.input,
            label_mapping=label_mapping,
            text_column=args.text_column,
            user_column=args.user_column,
            product_column=args.product_column,
            timestamp_column=args.timestamp_column,
            rating_column=args.rating_column,
            label_column=args.label_column,
        )
    except ExternalDatasetValidationError as exc:
        parser.error(str(exc))

    frame = loaded["data"]
    bundle = load_model_bundle(
        args.model,
        HF_MODEL_REVISION,
        allow_default_calibration=args.allow_default_calibration,
    )
    predict_fn = make_predict_fn(
        bundle.tokenizer,
        bundle.model,
        batch_size=args.batch_size,
        temperature=bundle.temperature,
        max_length=bundle.max_length,
    )

    started = time.time()
    evaluation, predictions = evaluate_external_frame(
        frame,
        predict_fn,
        threshold=args.threshold,
    )
    seconds = time.time() - started

    report = {
        "dataset": str(args.input),
        "model": args.model,
        "model_source": bundle.model_source,
        "calibration_source": bundle.calibration_source,
        "calibration_mode": bundle.calibration_mode,
        "model_label_mapping": {
            "genuine": 0,
            "fake": 1,
        },
        "external_label_mapping": label_mapping,
        "seconds": float(seconds),
        "record_count": loaded["record_count"],
        "class_distribution": loaded["class_counts"],
        "missing": loaded["missing"],
        "duplicates": loaded["duplicates"],
        **evaluation,
    }

    report_path = Path(args.report)
    predictions_path = Path(args.predictions)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    predictions_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    predictions.to_csv(predictions_path, index=False)

    print(json.dumps(report, indent=2))
    print(f"Wrote evaluation report to {report_path}")
    print(f"Wrote per-review predictions to {predictions_path}")


if __name__ == "__main__":
    main()
