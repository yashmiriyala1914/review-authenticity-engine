import numpy as np
import pandas as pd
import pytest

from fraudscope import graph as gr
from fraudscope.external_datasets import ExternalDatasetValidationError
from scripts.evaluate_external_graph import (
    apply_evaluation_partition,
    evaluate_external_graph_frame,
    parse_label_mapping,
    precision_at_k,
    reviewer_binary_metrics,
)


def synthetic_graph_frame():
    rows = []
    for reviewer in range(8):
        label = 1 if reviewer < 4 else 0
        for review_index in range(2):
            rows.append({
                "text": f"fake template review {reviewer}" if label else f"genuine review {reviewer}",
                "user_id": f"u{reviewer}",
                "product_id": "p0",
                "timestamp": pd.Timestamp("2024-01-01") + pd.Timedelta(hours=review_index),
                "rating": 5 if label else 3,
                "label": label,
                "tier": 1 if label else 0,
            })
    return pd.DataFrame(rows)


def mock_predict(texts):
    return np.array([
        [0.1, 0.9] if "fake" in text else [0.8, 0.2]
        for text in texts
    ])


def test_explicit_label_mapping_parser():
    assert parse_label_mapping(["legitimate=0", "filtered=1"]) == {
        "legitimate": 0,
        "filtered": 1,
    }


@pytest.mark.parametrize("entries", [[], ["fake"], ["fake=2"]])
def test_explicit_label_mapping_parser_rejects_invalid(entries):
    with pytest.raises(ExternalDatasetValidationError):
        parse_label_mapping(entries)


def test_missing_reviewer_metadata_makes_graph_unavailable():
    frame = synthetic_graph_frame().drop(columns=["user_id"])
    result = evaluate_external_graph_frame(frame, mock_predict)
    assert result["available"] is False
    assert "missing graph metadata" in result["reason"]


def test_missing_product_metadata_makes_graph_unavailable():
    frame = synthetic_graph_frame().drop(columns=["product_id"])
    result = evaluate_external_graph_frame(frame, mock_predict)
    assert result["available"] is False
    assert "missing graph metadata" in result["reason"]


def test_missing_or_invalid_timestamp_makes_graph_unavailable():
    frame = synthetic_graph_frame()
    frame["timestamp"] = frame["timestamp"].astype(object)
    frame.loc[0, "timestamp"] = "not-a-date"
    result = evaluate_external_graph_frame(frame, mock_predict)
    assert result["available"] is False
    assert "invalid graph metadata" in result["reason"]


def test_evaluation_partition_is_isolated_from_outside_rows():
    frame = synthetic_graph_frame()
    frame["partition"] = "train"
    frame.iloc[:8, frame.columns.get_loc("partition")] = "evaluation"
    selected, protocol = apply_evaluation_partition(
        frame,
        partition_column="partition",
        partition_value="evaluation",
        evaluation_fraction=1.0,
    )
    assert set(selected["partition"]) == {"evaluation"}
    assert len(selected) == 8
    assert protocol["source_rows"] == len(frame)
    assert protocol["evaluation_rows"] == len(selected)


def test_reviewer_disjoint_partition_uses_only_selected_reviewers():
    frame = synthetic_graph_frame()
    selected, protocol = apply_evaluation_partition(
        frame,
        evaluation_fraction=0.5,
        seed=7,
    )
    reviewer_ids = set(selected["user_id"])
    assert len(reviewer_ids) == 4
    assert protocol["evaluation_reviewers"] == 4
    assert not selected.empty


def test_label_tier_not_passed_to_graph_construction():
    frame = synthetic_graph_frame()
    received_texts = []

    def predict_fn(texts):
        received_texts.extend(texts)
        return np.array([
            [0.1, 0.9] if "fake" in text else [0.8, 0.2]
            for text in texts
        ])

    result = evaluate_external_graph_frame(
        frame,
        predict_fn,
        min_size=4,
        max_size=8,
    )
    assert result["available"] is True
    assert all("tier" not in text for text in received_texts)
    assert all("label" not in text for text in received_texts)


def test_graph_only_and_combined_rankings_are_available_separately():
    frame = synthetic_graph_frame()
    result = evaluate_external_graph_frame(
        frame,
        mock_predict,
        nlp_weight=0.3,
        min_size=4,
        max_size=8,
    )
    assert result["available"] is True
    assert "graph_only" in result["ranking_metrics"]
    assert "combined" in result["ranking_metrics"]
    assert "precision_at_k" in result["ranking_metrics"]["graph_only"]
    assert "precision_at_k" in result["ranking_metrics"]["combined"]


def test_reviewer_metrics_and_precision_at_k():
    y_true = pd.Series([1, 1, 0, 0])
    scores = pd.Series([0.9, 0.8, 0.7, 0.1])
    metrics = reviewer_binary_metrics(y_true, scores, threshold=0.5)
    assert metrics["precision"] == pytest.approx(2 / 3)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["f1"] == pytest.approx(0.8)
    assert metrics["roc_auc"] == pytest.approx(1.0)
    assert metrics["pr_auc"] == pytest.approx(1.0)

    graph = gr.nx.Graph()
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


def test_embedding_failure_falls_back_to_behavior_only():
    frame = synthetic_graph_frame()

    def failing_embeddings(frame, embedder):
        raise RuntimeError("embedder unavailable")

    result = evaluate_external_graph_frame(
        frame,
        mock_predict,
        min_size=4,
        max_size=8,
        use_embeddings=True,
        embedding_fn=failing_embeddings,
    )
    assert result["available"] is True
    assert result["embedding_status"] == "unavailable"
    assert "behavior-only graph used" in result["embedding_warning"]
