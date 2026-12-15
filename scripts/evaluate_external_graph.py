"""Evaluate Louvain reviewer groups on an authorized external CSV."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fraudscope import graph as gr  # noqa: E402
from fraudscope.config import HF_MODEL_REVISION, MODEL_ID, RESULTS_DIR  # noqa: E402
from fraudscope.external_datasets import (  # noqa: E402
    ExternalDatasetValidationError,
    load_external_dataset,
)
from fraudscope.metrics import average_precision, roc_auc  # noqa: E402
from fraudscope.model import load_model_bundle, make_predict_fn  # noqa: E402

PredictFn = Callable[[list[str]], np.ndarray]
EmbeddingFn = Callable[[pd.DataFrame, str], Mapping[str, np.ndarray]]


def parse_label_mapping(entries: list[str]) -> dict[str, int]:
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
        key, value = key.strip(), value.strip()
        if not key:
            raise ExternalDatasetValidationError("label mapping keys cannot be empty")
        if value not in ("0", "1"):
            raise ExternalDatasetValidationError(
                f"invalid label mapping '{entry}'; value must be 0 or 1"
            )
        mapping[key] = int(value)
    return mapping


def build_application_embeddings(
    frame: pd.DataFrame,
    embedder: str = "all-MiniLM-L6-v2",
) -> dict[str, np.ndarray]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(embedder)
    vectors = np.asarray(
        model.encode(
            frame["text"].fillna("").astype(str).tolist(),
            batch_size=128,
            show_progress_bar=False,
        )
    )
    if vectors.ndim != 2 or len(vectors) != len(frame):
        raise RuntimeError("sentence embedder returned an invalid embedding array")

    frame = frame.copy()
    frame["_embedding_index"] = np.arange(len(frame))
    return {
        str(user_id): vectors[indexes["_embedding_index"].to_numpy()].mean(axis=0)
        for user_id, indexes in frame.groupby("user_id")
    }


def _missing_count(frame: pd.DataFrame, column: str) -> int:
    if column not in frame.columns:
        return int(len(frame))
    values = frame[column]
    if column in ("user_id", "product_id"):
        missing = values.isna() | values.fillna("").astype(str).str.strip().eq("")
        return int(missing.sum())
    return int(values.isna().sum())


def apply_evaluation_partition(
    frame: pd.DataFrame,
    *,
    partition_column: str | None = None,
    partition_value: str | None = None,
    evaluation_fraction: float = 1.0,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Build one explicit evaluation partition; graph use stops at this frame."""
    if not 0.0 < evaluation_fraction <= 1.0:
        raise ExternalDatasetValidationError(
            "evaluation_fraction must be greater than 0 and at most 1"
        )

    protocol: dict[str, Any] = {
        "partition_column": partition_column,
        "partition_value": partition_value,
        "evaluation_fraction": float(evaluation_fraction),
        "seed": int(seed),
        "source_rows": int(len(frame)),
    }
    selected = frame.copy()

    if partition_column is not None:
        if partition_column not in selected.columns:
            raise ExternalDatasetValidationError(
                f"partition column '{partition_column}' is missing"
            )
        if partition_value is None:
            raise ExternalDatasetValidationError(
                "partition_value is required when partition_column is supplied"
            )
        selected = selected[
            selected[partition_column].fillna("").astype(str) == str(partition_value)
        ].copy()

    protocol["rows_after_partition"] = int(len(selected))
    if selected.empty:
        raise ExternalDatasetValidationError(
            "evaluation partition contains no records"
        )

    if evaluation_fraction < 1.0:
        if "user_id" not in selected.columns:
            raise ExternalDatasetValidationError(
                "reviewer-disjoint evaluation requires a user_id column"
            )
        valid_reviewers = (
            selected["user_id"].dropna().astype(str).str.strip()
        )
        valid_reviewers = sorted(set(valid_reviewers[valid_reviewers.ne("")]))
        if not valid_reviewers:
            raise ExternalDatasetValidationError(
                "evaluation partition has no valid reviewer IDs"
            )
        rng = np.random.default_rng(seed)
        count = max(1, int(round(len(valid_reviewers) * evaluation_fraction)))
        held_out = set(
            np.asarray(valid_reviewers, dtype=object)[
                rng.choice(len(valid_reviewers), size=count, replace=False)
            ].tolist()
        )
        selected = selected[
            selected["user_id"].fillna("").astype(str).isin(held_out)
        ].copy()

    protocol["evaluation_rows"] = int(len(selected))
    protocol["evaluation_reviewers"] = int(
        selected["user_id"].nunique(dropna=True)
        if "user_id" in selected.columns
        else 0
    )
    return selected.reset_index(drop=True), protocol


def reviewer_binary_metrics(
    y_true: pd.Series,
    scores: pd.Series,
    threshold: float,
) -> dict[str, Any]:
    y = y_true.to_numpy(dtype=int)
    s = scores.to_numpy(dtype=float)
    predicted = s >= threshold
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))

    tp = int(np.sum(predicted & (y == 1)))
    fp = int(np.sum(predicted & (y == 0)))
    fn = int(np.sum(~predicted & (y == 1)))
    tn = int(np.sum(~predicted & (y == 0)))

    def finite_or_none(value: float) -> float | None:
        return float(value) if np.isfinite(value) else None

    return {
        "reviewer_count": int(len(y)),
        "fake_reviewers": positives,
        "genuine_reviewers": negatives,
        "precision": float(tp / (tp + fp)) if tp + fp else None,
        "recall": float(tp / (tp + fn)) if positives else None,
        "f1": (
            float(2 * tp / (2 * tp + fp + fn))
            if (2 * tp + fp + fn)
            else None
        ),
        "fpr": float(fp / (fp + tn)) if negatives else None,
        "roc_auc": finite_or_none(roc_auc(y, s)) if positives and negatives else None,
        "pr_auc": finite_or_none(average_precision(y, s)) if positives else None,
        "threshold": float(threshold),
    }


def precision_at_k(
    clusters: list[gr.Cluster],
    is_fake: Mapping[str, bool],
    ks: Iterable[int],
) -> dict[str, float]:
    out: dict[str, float] = {}
    for k in ks:
        users = {user for cluster in clusters[:k] for user in cluster.users}
        out[f"p@{k}"] = (
            sum(bool(is_fake.get(user)) for user in users) / len(users)
            if users
            else 0.0
        )
    return out


def evaluate_external_graph_frame(
    frame: pd.DataFrame,
    predict_fn: PredictFn | None = None,
    *,
    nlp_weight: float = 0.3,
    threshold: float = 0.5,
    min_size: int = 4,
    max_size: int = 30,
    seed: int = 42,
    use_embeddings: bool = False,
    embedder: str = "all-MiniLM-L6-v2",
    embedding_fn: EmbeddingFn | None = None,
) -> dict[str, Any]:
    """Evaluate graph-only and NLP-assisted rankings for one permitted partition."""
    if not 0.0 <= nlp_weight <= 1.0:
        raise ExternalDatasetValidationError("nlp_weight must be between 0 and 1")
    if not 0.0 <= threshold <= 1.0:
        raise ExternalDatasetValidationError("threshold must be between 0 and 1")
    if "label" not in frame.columns:
        raise ExternalDatasetValidationError("frame requires mapped ground-truth label")

    required = ("user_id", "product_id", "timestamp")
    missing_columns = [column for column in required if column not in frame.columns]
    if missing_columns:
        return {
            "available": False,
            "reason": "missing graph metadata: " + ", ".join(missing_columns),
            "groups": [],
            "reviewer_predictions": [],
        }

    graph_frame = frame.copy()
    graph_frame["timestamp"] = pd.to_datetime(
        graph_frame["timestamp"], errors="coerce", utc=True, format="mixed"
    )
    graph_frame = graph_frame.rename(columns={"product_id": "asin"})
    missing_reviewers = _missing_count(graph_frame, "user_id")
    missing_products = _missing_count(graph_frame, "asin")
    missing_timestamps = int(graph_frame["timestamp"].isna().sum())
    if missing_reviewers or missing_products or missing_timestamps:
        return {
            "available": False,
            "reason": (
                f"invalid graph metadata: {missing_reviewers} missing reviewer IDs, "
                f"{missing_products} missing product IDs, "
                f"{missing_timestamps} invalid timestamps"
            ),
            "groups": [],
            "reviewer_predictions": [],
        }

    graph_frame = graph_frame.dropna(
        subset=["user_id", "asin", "timestamp"]
    ).reset_index(drop=True)
    if graph_frame.empty:
        return {
            "available": False,
            "reason": "evaluation partition has no usable graph rows",
            "groups": [],
            "reviewer_predictions": [],
        }

    graph_frame["p_fake"] = np.nan
    if predict_fn is not None and "text" in graph_frame.columns:
        scorable = graph_frame["text"].fillna("").astype(str).str.strip().ne("")
        texts = graph_frame.loc[scorable, "text"].astype(str).tolist()
        if texts:
            output = np.asarray(predict_fn(texts), dtype=float)
            if output.ndim == 2:
                if output.shape[1] < 2:
                    raise ExternalDatasetValidationError(
                        "model output must contain genuine and fake probabilities"
                    )
                fake_probabilities = output[:, 1]
            elif output.ndim == 1:
                fake_probabilities = output
            else:
                raise ExternalDatasetValidationError(
                    "model returned an invalid probability array"
                )
            if len(fake_probabilities) != len(texts):
                raise ExternalDatasetValidationError(
                    "model output length must equal the evaluated text count"
                )
            if not np.isfinite(fake_probabilities).all():
                raise ExternalDatasetValidationError(
                    "model returned missing or non-finite probabilities"
                )
            graph_frame.loc[scorable, "p_fake"] = np.clip(fake_probabilities, 0, 1)

    embedding_status = "not_requested"
    embedding_warning = None
    user_embeddings = None
    if use_embeddings:
        try:
            fn = embedding_fn or build_application_embeddings
            user_embeddings = dict(fn(graph_frame, embedder))
            if not user_embeddings:
                raise RuntimeError("sentence embedder returned no reviewer embeddings")
            embedding_status = "available"
        except Exception as exc:
            user_embeddings = None
            embedding_status = "unavailable"
            embedding_warning = (
                "sentence embeddings unavailable; behavior-only graph used: "
                f"{exc}"
            )

    graph = gr.build_reviewer_graph(
        graph_frame,
        user_embeddings=user_embeddings,
        weights=gr.EdgeWeights(),
    )
    communities = gr.detect_communities(graph, seed=seed)
    user_products = graph_frame.groupby("user_id")["asin"].apply(set).to_dict()
    user_probs, user_shares = (
        gr.reviewer_fake_probabilities(graph_frame, "p_fake")
        if graph_frame["p_fake"].notna().any()
        else ({}, {})
    )

    graph_only = gr.score_clusters(
        graph,
        communities,
        user_products,
        min_size=min_size,
        max_size=max_size,
        user_fake_probabilities=user_probs,
        user_fake_probability_shares=user_shares,
        nlp_weight=0.0,
    )
    combined = gr.score_clusters(
        graph,
        communities,
        user_products,
        min_size=min_size,
        max_size=max_size,
        user_fake_probabilities=user_probs,
        user_fake_probability_shares=user_shares,
        nlp_weight=nlp_weight,
    )

    is_fake = (
        graph_frame.groupby("user_id")["label"].max().astype(bool).to_dict()
    )
    reviewer_labels = (
        graph_frame.groupby("user_id")["label"].max().rename("ground_truth_fake")
    )
    reviewer_probability = pd.Series(user_probs, name="mean_fake_probability")
    reviewer_probability = reviewer_probability.reindex(reviewer_labels.index)
    reviewer_predicted = (
        reviewer_probability.ge(threshold).astype("boolean")
    )
    reviewer_predictions = pd.DataFrame({
        "user_id": reviewer_labels.index,
        "ground_truth_fake": reviewer_labels.to_numpy(dtype=int),
        "mean_fake_probability": reviewer_probability.to_numpy(dtype=float),
    })
    reviewer_predictions["predicted_fake"] = reviewer_predicted.to_numpy(dtype=bool)
    valid_reviewer_scores = reviewer_predictions[
        reviewer_predictions["mean_fake_probability"].notna()
    ]

    ranking_metrics = {
        "graph_only": {
            "precision_at_k": precision_at_k(graph_only, is_fake, (10, 25, 50, 100)),
            "ranking_changed": False,
        },
        "combined": {
            "precision_at_k": precision_at_k(combined, is_fake, (10, 25, 50, 100)),
            "ranking_changed": (
                [cluster.cluster_id for cluster in graph_only]
                != [cluster.cluster_id for cluster in combined]
            ),
        },
    }

    reviewer_metrics = (
        reviewer_binary_metrics(
            valid_reviewer_scores["ground_truth_fake"],
            valid_reviewer_scores["mean_fake_probability"],
            threshold,
        )
        if not valid_reviewer_scores.empty
        else {
            "reviewer_count": 0,
            "precision": None,
            "recall": None,
            "f1": None,
            "fpr": None,
            "roc_auc": None,
            "pr_auc": None,
            "threshold": float(threshold),
        }
    )

    def groups_from(clusters: list[gr.Cluster]) -> list[dict[str, Any]]:
        groups = []
        for cluster in clusters:
            member_reviews = graph_frame[
                graph_frame["user_id"].isin(set(cluster.users))
            ]
            ground_truth_fake_share = (
                member_reviews.groupby("user_id")["label"].max().astype(bool).mean()
                if len(member_reviews)
                else None
            )
            groups.append({
                "cluster_id": int(cluster.cluster_id),
                "reviewers": cluster.users,
                "reviewer_count": len(cluster.users),
                "review_count": int(len(member_reviews)),
                "product_count": int(cluster.products),
                "suspicion": float(cluster.suspicion),
                "graph_suspicion": float(cluster.graph_suspicion),
                "mean_fake_probability": cluster.mean_fake_probability,
                "fake_probability_share": cluster.fake_probability_share,
                "nlp_contribution": float(cluster.nlp_contribution),
                "evaluation_fake_reviewer_share": ground_truth_fake_share,
            })
        return groups

    graph_only_groups = groups_from(graph_only)
    combined_groups = groups_from(combined)
    return {
        "available": True,
        "reason": None,
        "embedding_status": embedding_status,
        "embedding_warning": embedding_warning,
        "graph": {
            "nodes": int(graph.number_of_nodes()),
            "edges": int(graph.number_of_edges()),
            "communities": int(len(communities)),
            "candidate_clusters": int(len(combined)),
        },
        "reviewer_metrics": reviewer_metrics,
        "ranking_metrics": ranking_metrics,
        "groups": combined_groups,
        "graph_only_groups": graph_only_groups,
        "reviewer_predictions": reviewer_predictions.to_dict(orient="records"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate reviewer groups on an authorized external CSV."
    )
    parser.add_argument("--input", required=True)
    parser.add_argument("--label-map", action="append", required=True, metavar="KEY=0|1")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--nlp-weight", type=float, default=0.3)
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
    parser.add_argument("--partition-column")
    parser.add_argument("--partition-value")
    parser.add_argument(
        "--evaluation-fraction",
        type=float,
        default=1.0,
        help="Fraction of reviewers in the partition used for evaluation",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-size", type=int, default=4)
    parser.add_argument("--max-size", type=int, default=30)
    parser.add_argument("--embeddings", action="store_true")
    parser.add_argument("--embedder", default="all-MiniLM-L6-v2")
    parser.add_argument("--report", default=str(RESULTS_DIR / "external_graph_eval.json"))
    parser.add_argument(
        "--reviewers",
        default=str(RESULTS_DIR / "external_reviewer_predictions.csv"),
    )
    parser.add_argument(
        "--groups",
        default=str(RESULTS_DIR / "external_suspicious_groups.csv"),
    )
    args = parser.parse_args()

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
        partition, protocol = apply_evaluation_partition(
            loaded["data"],
            partition_column=args.partition_column,
            partition_value=args.partition_value,
            evaluation_fraction=args.evaluation_fraction,
            seed=args.seed,
        )

        predict_fn = None
        if "text" in partition.columns:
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

        evaluation = evaluate_external_graph_frame(
            partition,
            predict_fn,
            nlp_weight=args.nlp_weight,
            threshold=args.threshold,
            min_size=args.min_size,
            max_size=args.max_size,
            seed=args.seed,
            use_embeddings=args.embeddings,
            embedder=args.embedder,
        )
    except (ExternalDatasetValidationError, RuntimeError) as exc:
        parser.error(str(exc))

    report = {
        "dataset": str(args.input),
        "model": args.model,
        "model_source": bundle.model_source,
        "calibration_source": bundle.calibration_source,
        "calibration_mode": bundle.calibration_mode,
        "external_label_mapping": label_mapping,
        "evaluation_protocol": protocol,
        "record_count": loaded["record_count"],
        "class_distribution": loaded["class_counts"],
        "missing": loaded["missing"],
        "duplicates": loaded["duplicates"],
        "threshold": float(args.threshold),
        "nlp_weight": float(args.nlp_weight),
        **evaluation,
    }

    report_path = Path(args.report)
    reviewer_path = Path(args.reviewers)
    group_path = Path(args.groups)
    for path in (report_path, reviewer_path, group_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    pd.DataFrame(evaluation["reviewer_predictions"]).to_csv(reviewer_path, index=False)
    pd.DataFrame(evaluation["groups"]).to_csv(group_path, index=False)

    print(json.dumps(report, indent=2))
    print(f"Wrote graph evaluation report to {report_path}")
    print(f"Wrote reviewer predictions to {reviewer_path}")
    print(f"Wrote suspicious groups to {group_path}")


if __name__ == "__main__":
    main()
