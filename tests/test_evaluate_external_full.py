import networkx as nx
import numpy as np
import pandas as pd
import pytest

from fraudscope import graph as gr
from fraudscope.external_datasets import ExternalDatasetValidationError
from scripts.evaluate_external_full import (
    evaluate_external_full_frame,
    parse_label_mapping,
    precision_at_k,
    reviewer_binary_metrics,
)


def synthetic_full_frame():
    rows = []
    for reviewer in range(8):
        fake = reviewer < 4
        for review_index in range(2):
            rows.append({
                "text": (
                    f"fake template review {reviewer}"
                    if fake
                    else f"genuine review {reviewer}"
                ),
                "user_id": f"u{reviewer}",
                "product_id": "p0",
                "timestamp": pd.Timestamp("2024-01-01") + pd.Timedelta(hours=review_index),
                "rating": 5 if fake else 3,
                "label": int(fake),
                "tier": 1 if fake else 0,
            })
    return pd.DataFrame(rows)


def mock_predict(texts):
    return np.array([
        [0.1, 0.9] if "fake" in text else [0.8, 0.2]
        for text in texts
    ])


def test_parse_explicit_label_mapping():
    assert parse_label_mapping(["legitimate=0", "filtered=1"]) == {
        "legitimate": 0,
        "filtered": 1,
    }


@pytest.mark.parametrize("entries", [[], ["fake"], ["fake=2"], ["=1"]])
def test_parse_label_mapping_rejects_invalid(entries):
    with pytest.raises(ExternalDatasetValidationError):
        parse_label_mapping(entries)


def test_unified_methods_use_the_same_partition():
    frame = synthetic_full_frame()
    frame["partition"] = "train"
    frame.loc[frame["user_id"].isin({"u0", "u1", "u2", "u3", "u4"}), "partition"] = "evaluation"
    partition = frame.loc[
        frame["partition"].eq("evaluation")
    ].reset_index(drop=True)

    result = evaluate_external_full_frame(
        partition,
        mock_predict,
        min_size=4,
        max_size=8,
    )
    assert len(result["review_predictions"]) == len(partition)
    assert set(result["comparison"]) >= {
        "nlp_only",
        "graph_only",
        "combined",
        "precision_at_k",
    }


def test_ground_truth_and_tier_are_not_passed_as_model_inputs():
    frame = synthetic_full_frame()
    received = []

    def predict_fn(texts):
        received.extend(texts)
        return np.array([
            [0.1, 0.9] if "fake" in text else [0.8, 0.2]
            for text in texts
        ])

    result = evaluate_external_full_frame(
        frame,
        predict_fn,
        min_size=4,
        max_size=8,
    )
    assert len(received) == len(frame)
    assert all("tier" not in text for text in received)
    assert all("label" not in text for text in received)
    assert result["individual"]["evaluated_reviews"] == len(frame)


def test_labels_do_not_change_graph_ranking():
    frame = synthetic_full_frame()
    baseline = evaluate_external_full_frame(
        frame,
        mock_predict,
        nlp_weight=0.3,
        min_size=4,
        max_size=8,
    )
    changed = frame.copy()
    changed["label"] = 1 - changed["label"]
    changed_result = evaluate_external_full_frame(
        changed,
        mock_predict,
        nlp_weight=0.3,
        min_size=4,
        max_size=8,
    )
    baseline_groups = baseline["group_detection"]["groups"]
    changed_groups = changed_result["group_detection"]["groups"]
    assert [
        (group["cluster_id"], group["suspicion"], group["reviewers"])
        for group in baseline_groups
    ] == [
        (group["cluster_id"], group["suspicion"], group["reviewers"])
        for group in changed_groups
    ]


def test_missing_graph_metadata_disables_groups_but_keeps_individual_results():
    frame = synthetic_full_frame().drop(columns=["product_id"])
    result = evaluate_external_full_frame(
        frame,
        mock_predict,
    )
    assert result["group_detection"]["available"] is False
    assert "missing graph metadata" in result["group_detection"]["reason"]
    assert result["individual"]["evaluated_reviews"] == len(frame)
    assert result["comparison"] == {}


def test_invalid_timestamp_disables_groups_but_keeps_individual_results():
    frame = synthetic_full_frame()
    frame["timestamp"] = frame["timestamp"].astype(object)
    frame.loc[0, "timestamp"] = "not-a-date"
    result = evaluate_external_full_frame(frame, mock_predict)
    assert result["group_detection"]["available"] is False
    assert "invalid graph metadata" in result["group_detection"]["reason"]
    assert result["individual"]["evaluated_reviews"] == len(frame)


def test_reviewer_metrics_and_precision_at_k():
    y_true = pd.Series([1, 1, 0, 0])
    scores = pd.Series([0.9, 0.8, 0.7, 0.1])
    metrics = reviewer_binary_metrics(y_true, scores, threshold=0.5)
    assert metrics["accuracy"] == pytest.approx(0.75)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(0.8)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)

    graph = nx.Graph()
    graph.add_edge("u1", "u2", weight=0.8, timing=0.8, text=0.5, overlap=0.5)
    graph.add_edge("u1", "u3", weight=0.8, timing=0.8, text=0.5, overlap=0.5)
    graph.add_edge("u2", "u3", weight=0.8, timing=0.8, text=0.5, overlap=0.5)
    clusters = gr.score_clusters(
        graph,
        [{"u1", "u2", "u3"}],
        min_size=3,
        max_size=3,
    )
    at_k = precision_at_k(clusters, {"u1": True, "u2": False, "u3": True}, (1,))
    assert at_k["p@1"] == pytest.approx(2 / 3)


def test_single_class_reviewer_metrics_mark_auc_unavailable():
    y_true = pd.Series([1, 1])
    scores = pd.Series([0.9, 0.8])
    metrics = reviewer_binary_metrics(y_true, scores, threshold=0.5)
    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] is None
    assert metrics["fpr"] is None
    assert metrics["recall"] == pytest.approx(1.0)


def test_nlp_graph_and_combined_comparison_is_reported():
    result = evaluate_external_full_frame(
        synthetic_full_frame(),
        mock_predict,
        nlp_weight=0.3,
        min_size=4,
        max_size=8,
    )
    assert result["group_detection"]["available"] is True
    assert set(result["comparison"]["nlp_only"]) >= {
        "accuracy",
        "precision",
        "recall",
        "f1",
        "fpr",
        "roc_auc",
        "pr_auc",
    }
    assert "graph_only" in result["comparison"]
    assert "combined" in result["comparison"]
    assert "graph_only" in result["comparison"]["precision_at_k"]
    assert "combined" in result["comparison"]["precision_at_k"]


def test_embedding_failure_is_reported_and_graph_still_runs():
    def failing_embeddings(frame, embedder):
        raise RuntimeError("embedder unavailable")

    result = evaluate_external_full_frame(
        synthetic_full_frame(),
        mock_predict,
        min_size=4,
        max_size=8,
        use_embeddings=True,
        embedding_fn=failing_embeddings,
    )
    assert result["group_detection"]["available"] is True
    assert result["group_detection"]["embedding_status"] == "unavailable"
    assert "behavior-only graph used" in result["group_detection"]["embedding_warning"]
