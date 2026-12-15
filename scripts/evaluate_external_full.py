"""Unified individual and reviewer-group evaluation for an external CSV."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping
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
from scripts.evaluate_external import (  # noqa: E402
    evaluate_external_frame,
    parse_label_mapping,
)
from scripts.evaluate_external_graph import (  # noqa: E402
    apply_evaluation_partition,
)


def finite_or_none(value: float) -> float | None:
    return float(value) if np.isfinite(value) else None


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
    return {
        "reviewer_count": int(len(y)),
        "fake_reviewers": positives,
        "genuine_reviewers": negatives,
        "accuracy": float((tp + tn) / len(y)) if len(y) else None,
        "precision": float(tp / (tp + fp)) if tp + fp else None,
        "recall": float(tp / (tp + fn)) if positives else None,
        "f1": float(2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None,
        "fpr": float(fp / (fp + tn)) if negatives else None,
        "roc_auc": (
            finite_or_none(roc_auc(y, s))
            if positives and negatives
            else None
        ),
        "pr_auc": (
            finite_or_none(average_precision(y, s))
            if positives and negatives
            else None
        ),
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


def build_user_embeddings(
    frame: pd.DataFrame,
    embedder: str,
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

    indexed = frame.copy()
    indexed["_embedding_index"] = np.arange(len(indexed))
    return {
        str(user_id): vectors[indexes["_embedding_index"].to_numpy()].mean(axis=0)
        for user_id, indexes in indexed.groupby("user_id")
    }


def evaluate_external_full_frame(
    frame: pd.DataFrame,
    predict_fn,
    *,
    threshold: float = 0.5,
    nlp_weight: float = 0.3,
    min_size: int = 4,
    max_size: int = 30,
    seed: int = 42,
    use_embeddings: bool = False,
    embedder: str = "all-MiniLM-L6-v2",
    embedding_fn=None,
) -> dict[str, Any]:
    """Run individual, graph-only, and combined evaluation on one partition."""
    if not 0.0 <= threshold <= 1.0:
        raise ExternalDatasetValidationError("threshold must be between 0 and 1")
    if not 0.0 <= nlp_weight <= 1.0:
        raise ExternalDatasetValidationError("nlp_weight must be between 0 and 1")
    if "label" not in frame.columns:
        raise ExternalDatasetValidationError("frame requires mapped ground-truth labels")

    individual, review_predictions = evaluate_external_frame(
        frame,
        predict_fn,
        threshold=threshold,
    )

    graph_metadata = ("user_id", "product_id", "timestamp")
    missing_columns = [
        column for column in graph_metadata if column not in frame.columns
    ]
    if missing_columns:
        return {
            "individual": individual,
            "review_predictions": review_predictions,
            "reviewer_results": [],
            "group_detection": {
                "available": False,
                "reason": "missing graph metadata: " + ", ".join(missing_columns),
                "graph": {},
                "embedding_status": "not_requested",
                "embedding_warning": None,
                "groups": [],
                "graph_only_groups": [],
            },
            "comparison": {},
        }

    graph_frame = review_predictions.copy()
    graph_frame["timestamp"] = pd.to_datetime(
        graph_frame["timestamp"],
        errors="coerce",
        utc=True,
        format="mixed",
    )
    graph_frame = graph_frame.rename(columns={"product_id": "asin"})
    graph_frame["p_fake"] = graph_frame["p_fake"].fillna(np.nan)

    missing_reviewers = int(
        graph_frame["user_id"].isna().sum()
        + graph_frame["user_id"].fillna("").astype(str).str.strip().eq("").sum()
    )
    missing_products = int(
        graph_frame["asin"].isna().sum()
        + graph_frame["asin"].fillna("").astype(str).str.strip().eq("").sum()
    )
    missing_timestamps = int(graph_frame["timestamp"].isna().sum())
    if missing_reviewers or missing_products or missing_timestamps:
        return {
            "individual": individual,
            "review_predictions": review_predictions,
            "reviewer_results": [],
            "group_detection": {
                "available": False,
                "reason": (
                    f"invalid graph metadata: {missing_reviewers} missing reviewer IDs, "
                    f"{missing_products} missing product IDs, "
                    f"{missing_timestamps} invalid timestamps"
                ),
                "graph": {},
                "embedding_status": "not_requested",
                "embedding_warning": None,
                "groups": [],
                "graph_only_groups": [],
            },
            "comparison": {},
        }

    graph_frame = graph_frame.dropna(
        subset=["user_id", "asin", "timestamp"]
    ).reset_index(drop=True)

    embedding_status = "not_requested"
    embedding_warning = None
    user_embeddings = None
    if use_embeddings:
        try:
            fn = embedding_fn or build_user_embeddings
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
    user_probs, user_shares = gr.reviewer_fake_probabilities(
        graph_frame,
        probability_column="p_fake",
    )

    graph_only_clusters = gr.score_clusters(
        graph,
        communities,
        user_products,
        min_size=min_size,
        max_size=max_size,
        user_fake_probabilities=user_probs,
        user_fake_probability_shares=user_shares,
        nlp_weight=0.0,
    )
    combined_clusters = gr.score_clusters(
        graph,
        communities,
        user_products,
        min_size=min_size,
        max_size=max_size,
        user_fake_probabilities=user_probs,
        user_fake_probability_shares=user_shares,
        nlp_weight=nlp_weight,
    )

    is_fake = graph_frame.groupby("user_id")["label"].max().astype(bool).to_dict()
    reviewer_truth = pd.Series(
        graph_frame.groupby("user_id")["label"].max(),
        name="ground_truth_fake",
    )

    nlp_scores = pd.Series(user_probs, dtype=float).reindex(reviewer_truth.index)
    graph_scores = pd.Series(0.0, index=reviewer_truth.index, dtype=float)
    combined_scores = pd.Series(0.0, index=reviewer_truth.index, dtype=float)

    for cluster in graph_only_clusters:
        for user in cluster.users:
            graph_scores.loc[user] = max(
                float(graph_scores.loc[user]),
                float(cluster.graph_suspicion),
            )
    for cluster in combined_clusters:
        for user in cluster.users:
            combined_scores.loc[user] = max(
                float(combined_scores.loc[user]),
                float(cluster.suspicion),
            )

    reviewer_results = pd.DataFrame({
        "user_id": reviewer_truth.index,
        "ground_truth_fake": reviewer_truth.to_numpy(dtype=int),
        "nlp_reviewer_score": nlp_scores.to_numpy(dtype=float),
        "graph_only_reviewer_score": graph_scores.to_numpy(dtype=float),
        "combined_reviewer_score": combined_scores.to_numpy(dtype=float),
    })
    reviewer_results["nlp_predicted_fake"] = (
        reviewer_results["nlp_reviewer_score"].ge(threshold)
    )
    reviewer_results["graph_only_predicted_fake"] = (
        reviewer_results["graph_only_reviewer_score"].ge(threshold)
    )
    reviewer_results["combined_predicted_fake"] = (
        reviewer_results["combined_reviewer_score"].ge(threshold)
    )

    def reviewer_method_metrics(method: str) -> dict[str, Any]:
        score_column = {
            "nlp_only": "nlp_reviewer_score",
            "graph_only": "graph_only_reviewer_score",
            "combined": "combined_reviewer_score",
        }[method]
        valid = reviewer_results[
            reviewer_results[score_column].notna()
            & np.isfinite(reviewer_results[score_column])
        ]
        if valid.empty:
            return {
                "reviewer_count": 0,
                "accuracy": None,
                "precision": None,
                "recall": None,
                "f1": None,
                "fpr": None,
                "roc_auc": None,
                "pr_auc": None,
            }
        return reviewer_binary_metrics(
            valid["ground_truth_fake"],
            valid[score_column],
            threshold,
        )

    def clusters_to_export(
        clusters: list[gr.Cluster],
    ) -> list[dict[str, Any]]:
        exported = []
        for cluster in clusters:
            members = set(cluster.users)
            member_reviews = graph_frame[graph_frame["user_id"].isin(members)]
            fake_share = (
                member_reviews.groupby("user_id")["label"].max().astype(bool).mean()
                if len(member_reviews)
                else None
            )
            exported.append({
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
                "evaluation_fake_reviewer_share": fake_share,
            })
        return exported

    graph_only_groups = clusters_to_export(graph_only_clusters)
    combined_groups = clusters_to_export(combined_clusters)
    comparison = {
        "nlp_only": reviewer_method_metrics("nlp_only"),
        "graph_only": reviewer_method_metrics("graph_only"),
        "combined": reviewer_method_metrics("combined"),
        "precision_at_k": {
            "graph_only": precision_at_k(
                graph_only_clusters,
                is_fake,
                (10, 25, 50, 100),
            ),
            "combined": precision_at_k(
                combined_clusters,
                is_fake,
                (10, 25, 50, 100),
            ),
        },
        "cluster_ranking_changed": (
            [cluster.cluster_id for cluster in graph_only_clusters]
            != [cluster.cluster_id for cluster in combined_clusters]
        ),
    }

    return {
        "individual": individual,
        "review_predictions": review_predictions,
        "reviewer_results": reviewer_results,
        "group_detection": {
            "available": True,
            "reason": None,
            "graph": {
                "nodes": int(graph.number_of_nodes()),
                "edges": int(graph.number_of_edges()),
                "communities": int(len(communities)),
                "candidate_clusters": int(len(combined_clusters)),
            },
            "embedding_status": embedding_status,
            "embedding_warning": embedding_warning,
            "groups": combined_groups,
            "graph_only_groups": graph_only_groups,
        },
        "comparison": comparison,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Unified external text and reviewer-group evaluation."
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
    parser.add_argument("--evaluation-fraction", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-size", type=int, default=4)
    parser.add_argument("--max-size", type=int, default=30)
    parser.add_argument("--embeddings", action="store_true")
    parser.add_argument("--embedder", default="all-MiniLM-L6-v2")
    parser.add_argument("--json-out", default=str(RESULTS_DIR / "external_full_eval.json"))
    parser.add_argument(
        "--reviews-out",
        default=str(RESULTS_DIR / "external_full_review_predictions.csv"),
    )
    parser.add_argument(
        "--reviewers-out",
        default=str(RESULTS_DIR / "external_full_reviewer_results.csv"),
    )
    parser.add_argument(
        "--groups-out",
        default=str(RESULTS_DIR / "external_full_suspicious_groups.csv"),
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
        evaluation = evaluate_external_full_frame(
            partition,
            predict_fn,
            threshold=args.threshold,
            nlp_weight=args.nlp_weight,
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
        "threshold": float(args.threshold),
        "nlp_weight": float(args.nlp_weight),
        "external_label_mapping": label_mapping,
        "model_label_mapping": {"genuine": 0, "fake": 1},
        "record_count": loaded["record_count"],
        "evaluation_partition": protocol,
        "class_distribution": loaded["class_counts"],
        "missing": loaded["missing"],
        "duplicates": loaded["duplicates"],
        "limitations": [
            "Graph construction is restricted to the documented evaluation partition.",
            "Ground-truth labels are evaluation-only and never enter model or graph ranking.",
            "Unavailable metrics are reported as null.",
            "Suspicious groups are evidence of coordination, not confirmed fraud.",
            "Missing or invalid graph metadata makes group evaluation unavailable.",
        ],
        "individual": evaluation["individual"],
        "group_detection": evaluation["group_detection"],
        "comparison": evaluation["comparison"],
    }

    json_path = Path(args.json_out)
    reviews_path = Path(args.reviews_out)
    reviewers_path = Path(args.reviewers_out)
    groups_path = Path(args.groups_out)
    for path in (json_path, reviews_path, reviewers_path, groups_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    evaluation["review_predictions"].to_csv(reviews_path, index=False)
    pd.DataFrame(evaluation["reviewer_results"]).to_csv(reviewers_path, index=False)
    pd.DataFrame(evaluation["group_detection"]["groups"]).to_csv(groups_path, index=False)

    print(json.dumps(report, indent=2))
    print(f"Wrote unified JSON report to {json_path}")
    print(f"Wrote review predictions to {reviews_path}")
    print(f"Wrote reviewer results to {reviewers_path}")
    print(f"Wrote suspicious groups to {groups_path}")


if __name__ == "__main__":
    main()
