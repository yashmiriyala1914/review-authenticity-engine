import pandas as pd

from fraudscope.ui.product_tab import (
    available_product_ids,
    group_results_frame,
    individual_results_frame,
)


def test_available_product_ids_are_sorted_and_unique():
    frame = pd.DataFrame({
        "asin": ["P2", None, "P1", "P2", "  "],
    })
    assert available_product_ids(frame) == ["P1", "P2"]


def test_available_product_ids_handles_missing_product_column():
    assert available_product_ids(pd.DataFrame({"text": ["review"]})) == []


def test_individual_results_exclude_ground_truth_fields():
    predictions = [{
        "text": "review",
        "user_id": "u1",
        "asin": "P1",
        "p_fake": 0.8,
        "p_genuine": 0.2,
        "predicted_label": "fake",
        "classification_threshold": 0.5,
        "label": 1,
        "tier": 4,
    }]
    frame = individual_results_frame(predictions)
    assert "label" not in frame.columns
    assert "tier" not in frame.columns
    assert frame.iloc[0]["p_fake"] == 0.8
    assert frame.iloc[0]["predicted_label"] == "fake"


def test_individual_results_empty_state():
    frame = individual_results_frame([])
    assert frame.empty
    assert "p_fake" in frame.columns
    assert "p_genuine" in frame.columns


def test_group_results_format_reviewers_and_shared_products():
    group_detection = {
        "groups": [{
            "cluster_id": 3,
            "reviewers": ["u1", "u2"],
            "reviewer_count": 2,
            "review_count": 4,
            "product_count": 2,
            "suspicion": 0.75,
            "graph_suspicion": 0.5,
            "mean_fake_probability": 0.8,
            "fake_probability_share": 0.5,
            "nlp_contribution": 0.24,
        }],
    }
    frame = group_results_frame(group_detection)
    assert frame.iloc[0]["reviewers"] == "u1; u2"
    assert frame.iloc[0]["shared_product_count"] == 2
    assert "product_count" not in frame.columns
