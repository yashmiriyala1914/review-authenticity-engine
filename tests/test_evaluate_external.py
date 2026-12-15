import numpy as np
import pandas as pd
import pytest

from scripts.evaluate_external import (
    evaluate_external_frame,
    parse_label_mapping,
)


def mock_predict(texts):
    return np.array([
        [1.0 - (0.9 if "fake" in text.lower() else 0.2),
         0.9 if "fake" in text.lower() else 0.2]
        for text in texts
    ])


def test_parse_explicit_label_mapping():
    assert parse_label_mapping(["legitimate=0", "filtered=1"]) == {
        "legitimate": 0,
        "filtered": 1,
    }


@pytest.mark.parametrize("entries", [[], ["fake"], ["fake=2"], ["=1"]])
def test_parse_label_mapping_rejects_invalid_entries(entries):
    from fraudscope.external_datasets import ExternalDatasetValidationError

    with pytest.raises(ExternalDatasetValidationError):
        parse_label_mapping(entries)


def test_evaluate_external_frame_scores_only_text():
    frame = pd.DataFrame({
        "text": ["fake review", "genuine review"],
        "label": [1, 0],
        "user_id": ["u1", "u2"],
    })
    seen = []

    def predict_fn(texts):
        seen.append(texts)
        return np.array([
            [0.1, 0.9],
            [0.8, 0.2],
        ])

    evaluation, predictions = evaluate_external_frame(frame, predict_fn, threshold=0.5)
    assert seen == [["fake review", "genuine review"]]
    assert evaluation["evaluated_reviews"] == 2
    assert evaluation["prediction_counts"] == {
        "fake": 1,
        "genuine": 1,
        "unavailable": 0,
    }
    assert evaluation["metrics"]["accuracy"] == pytest.approx(1.0)
    assert evaluation["metrics"]["roc_auc"] == pytest.approx(1.0)
    assert predictions["predicted_label"].tolist() == ["fake", "genuine"]


def test_missing_text_is_not_scored_or_discarded():
    frame = pd.DataFrame({
        "text": ["fake review", "", None],
        "label": [1, 0, 1],
        "user_id": ["u1", "u2", "u3"],
    })
    evaluation, predictions = evaluate_external_frame(frame, mock_predict)
    assert len(predictions) == 3
    assert evaluation["evaluated_reviews"] == 1
    assert evaluation["missing_text_skipped"] == 2
    assert evaluation["prediction_counts"]["unavailable"] == 2
    assert predictions["p_fake"].isna().sum() == 2


def test_single_class_metrics_mark_auc_unavailable():
    frame = pd.DataFrame({
        "text": ["review one", "review two"],
        "label": [1, 1],
    })
    evaluation, _ = evaluate_external_frame(frame, lambda texts: np.array([[0.1, 0.9], [0.2, 0.8]]))
    metrics = evaluation["metrics"]
    assert metrics["roc_auc"] is None
    assert metrics["pr_auc"] is None
    assert metrics["fpr"] is None
    assert metrics["recall"] == pytest.approx(1.0)


def test_ground_truth_is_not_passed_to_predict_fn():
    frame = pd.DataFrame({
        "text": ["text-only-input"],
        "label": [1],
        "tier": [4],
        "reviewer_id": ["u1"],
    })
    received = []

    def predict_fn(texts):
        received.extend(texts)
        return np.array([[0.2, 0.8]])

    evaluation, predictions = evaluate_external_frame(frame, predict_fn)
    assert received == ["text-only-input"]
    assert "tier" not in received
    assert predictions["ground_truth_label"].tolist() == [1]
    assert evaluation["evaluated_reviews"] == 1


def test_invalid_probability_output_length():
    frame = pd.DataFrame({"text": ["one", "two"], "label": [0, 1]})

    with pytest.raises(ValueError, match="one probability per review"):
        evaluate_external_frame(frame, lambda texts: np.array([[0.1, 0.9]]))


def test_non_finite_probabilities_are_rejected():
    frame = pd.DataFrame({"text": ["one"], "label": [1]})

    with pytest.raises(ValueError, match="non-finite"):
        evaluate_external_frame(
            frame,
            lambda texts: np.array([[0.1, np.inf]])
        )
