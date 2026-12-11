"""Compare the old and Phase 2 text classifiers on the saved test splits."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fraudscope.metrics import binary_report
from fraudscope.model import load_calibration, load_model, make_predict_fn


OLD_MODEL = "Smitvkohale/review-authenticity-engine"
NEW_MODEL = "models/distilbert_v2"
METRIC_COLUMNS = (
    "n",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "roc_auc",
    "pr_auc",
    "fpr",
    "brier",
)


def evaluate_model(model_id: str, frame: pd.DataFrame) -> dict:
    tokenizer, model = load_model(model_id)
    temperature, max_length = load_calibration(model_id)
    predict = make_predict_fn(
        tokenizer,
        model,
        batch_size=32,
        temperature=temperature,
        max_length=max_length,
    )
    probabilities = predict(frame["text"].astype(str).tolist())[:, 1]
    report = binary_report(frame["label"].to_numpy(), probabilities)
    report["temperature"] = temperature
    report["max_length"] = max_length
    return report


def comparison_table(salminen: dict, ott: dict) -> list[dict]:
    rows = []
    for dataset_name, dataset_results in (("Salminen", salminen), ("Ott", ott)):
        for model_name in ("old", "new"):
            row = {"dataset": dataset_name, "model": model_name}
            row.update({metric: dataset_results[model_name][metric] for metric in METRIC_COLUMNS})
            rows.append(row)
    return rows


def write_outputs(rows: list[dict], output_json: Path, output_csv: Path, old_model: str, new_model: str) -> None:
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    datasets = {
        dataset_name: {
            model_name: next(
                (row for row in rows if row["dataset"] == dataset_name and row["model"] == model_name),
                None,
            )
            for model_name in ("old", "new")
        }
        for dataset_name in ("Salminen", "Ott")
    }
    output_json.write_text(json.dumps({
        "old_model": old_model,
        "new_model": new_model,
        "datasets": datasets,
        "rows": rows,
    }, indent=2))
    fieldnames = ["dataset", "model", *METRIC_COLUMNS]
    with output_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--old-model", default=OLD_MODEL)
    parser.add_argument("--new-model", default=NEW_MODEL)
    parser.add_argument("--salminen-split", default="data/splits/test_salminen.parquet")
    parser.add_argument("--ott-split", default="data/splits/test_ott.parquet")
    parser.add_argument("--json-out", default="results/model_comparison.json")
    parser.add_argument("--csv-out", default="results/model_comparison.csv")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent.parent
    salminen = pd.read_parquet(root / args.salminen_split)
    ott = pd.read_parquet(root / args.ott_split)
    salminen_old = evaluate_model(args.old_model, salminen)
    salminen_new = evaluate_model(args.new_model, salminen)
    ott_old = evaluate_model(args.old_model, ott)
    ott_new = evaluate_model(args.new_model, ott)
    rows = comparison_table(
        {"old": salminen_old, "new": salminen_new},
        {"old": ott_old, "new": ott_new},
    )
    write_outputs(rows, root / args.json_out, root / args.csv_out, args.old_model, args.new_model)
    print(json.dumps({"old_model": args.old_model, "new_model": args.new_model, "rows": rows}, indent=2))
    print(f"Wrote {root / args.json_out}")
    print(f"Wrote {root / args.csv_out}")


if __name__ == "__main__":
    main()
