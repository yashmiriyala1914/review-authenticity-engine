"""Compare fixed thresholds selected only from validation data."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fraudscope.config import HF_MODEL_REVISION
from fraudscope.metrics import binary_report
from fraudscope.model import load_model_bundle, make_predict_fn

NEW_MODEL = "models/distilbert_v2"


def select_validation_thresholds(y_true, scores) -> dict[str, float]:
    """Select thresholds using validation data only."""
    import numpy as np

    y = np.asarray(y_true, dtype=int)
    s = np.asarray(scores, dtype=float)
    negatives = np.sort(s[y == 0])[::-1]

    thresholds = {"0.50": 0.5}
    for max_fpr in (0.10, 0.05, 0.01):
        allowed = int(np.floor(max_fpr * len(negatives)))
        threshold = negatives[allowed] if allowed < len(negatives) else -np.inf
        thresholds[f"validation_fpr_{max_fpr:g}"] = float(threshold)

    order = np.argsort(-s, kind="mergesort")
    y_sorted = y[order]
    s_sorted = s[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    precision = tp / (tp + fp)
    recall = tp / y_sorted.sum()
    f1 = np.divide(
        2 * precision * recall,
        precision + recall,
        out=np.zeros_like(precision, dtype=float),
        where=(precision + recall) != 0,
    )
    threshold = s_sorted[int(np.argmax(f1))]
    thresholds["validation_best_f1"] = float(threshold)
    return thresholds


def evaluate_scores(
    model_id: str,
    frame: pd.DataFrame,
    *,
    allow_default_calibration: bool = False,
) -> tuple[np.ndarray, dict]:
    bundle = load_model_bundle(
        model_id,
        HF_MODEL_REVISION,
        allow_default_calibration=allow_default_calibration,
    )
    predict = make_predict_fn(
        bundle.tokenizer,
        bundle.model,
        batch_size=32,
        temperature=bundle.temperature,
        max_length=bundle.max_length,
    )
    scores = predict(frame["text"].astype(str).tolist())[:, 1]
    return scores, {
        "temperature": bundle.temperature,
        "max_length": bundle.max_length,
        "calibration_mode": bundle.calibration_mode,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--new-model", default=NEW_MODEL)
    parser.add_argument("--validation-split", default="data/splits/val.parquet")
    parser.add_argument("--salminen-split", default="data/splits/test_salminen.parquet")
    parser.add_argument("--ott-split", default="data/splits/test_ott.parquet")
    parser.add_argument("--json-out", default="results/threshold_comparison.json")
    parser.add_argument("--csv-out", default="results/threshold_comparison.csv")
    parser.add_argument(
        "--allow-default-calibration",
        action="store_true",
        help="legacy opt-in; use default temperature 1.0 and max_length 256",
    )
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    validation = pd.read_parquet(root / args.validation_split)
    salminen = pd.read_parquet(root / args.salminen_split)
    ott = pd.read_parquet(root / args.ott_split)

    validation_scores, calibration = evaluate_scores(
        args.new_model,
        validation,
        allow_default_calibration=args.allow_default_calibration,
    )
    thresholds = select_validation_thresholds(validation["label"].to_numpy(), validation_scores)

    rows = []
    for dataset_name, frame in (("Salminen", salminen), ("Ott", ott)):
        test_scores, _ = evaluate_scores(
            args.new_model,
            frame,
            allow_default_calibration=args.allow_default_calibration,
        )
        for threshold_name, threshold in thresholds.items():
            report = binary_report(frame["label"].to_numpy(), test_scores, threshold=threshold)
            rows.append({"dataset": dataset_name, "threshold_name": threshold_name,
                         "threshold": threshold, **report})

    root.joinpath(args.json_out).parent.mkdir(parents=True, exist_ok=True)
    root.joinpath(args.csv_out).parent.mkdir(parents=True, exist_ok=True)
    root.joinpath(args.json_out).write_text(json.dumps({
        "model": args.new_model,
        "validation_split": args.validation_split,
        "calibration": calibration,
        "thresholds": thresholds,
        "rows": rows,
    }, indent=2))
    fieldnames = ["dataset", "threshold_name", "threshold", "n", "accuracy", "precision", "recall",
                  "f1", "roc_auc", "pr_auc", "fpr", "brier"]
    with root.joinpath(args.csv_out).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print(json.dumps({"model": args.new_model, "thresholds": thresholds, "rows": rows}, indent=2))
    print(f"Wrote {root / args.json_out}")
    print(f"Wrote {root / args.csv_out}")
    print(f"Wrote {root / args.json_out}")
    print(f"Wrote {root / args.csv_out}")


if __name__ == "__main__":
    main()
