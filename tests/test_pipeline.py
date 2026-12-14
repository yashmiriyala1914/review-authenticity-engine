import io

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from fraudscope import graph as gr
from fraudscope.pipeline import (
    PipelineInferenceError,
    PipelineValidationError,
    analyze_application_csv,
    classify_reviews,
    detect_reviewer_groups,
    normalize_column_names,
    prepare_application_frame,
)


def mock_score(texts, model_id, batch_size=32):
    return np.array([0.8 if "fake" in text.lower() else 0.2 for text in texts])


def valid_frame():
    return pd.DataFrame({
        "text": ["fake template review", "genuine purchase review", "fake again"],
        "user_id": ["u1", "u2", "u1"],
        "asin": ["P1", "P1", "P1"],
        "timestamp": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "rating": [5, 4, 1],
    })


def test_valid_csv_input():
    csv = io.StringIO(valid_frame().to_csv(index=False))
    frame = pd.read_csv(csv)
    prepared = prepare_application_frame(frame)
    assert list(prepared["text"]) == ["fake template review", "genuine purchase review", "fake again"]
    assert str(prepared["timestamp"].dtype).startswith("datetime64")


def test_column_aliases_are_normalized():
    frame = pd.DataFrame({
        "review_text": ["Good review"],
        "reviewer_id": ["r1"],
        "product": ["P9"],
        "review_date": ["2024-04-01"],
        "stars": ["5"],
    })
    normalized = normalize_column_names(frame)
    assert normalized["text"].iloc[0] == "Good review"
    assert normalized["user_id"].iloc[0] == "r1"
    assert normalized["asin"].iloc[0] == "P9"
    assert normalized["timestamp"].iloc[0] == "2024-04-01"
    assert normalized["rating"].iloc[0] == "5"


def test_mixed_case_spaces_and_hyphens_column_aliases():
    frame = pd.DataFrame({
        "Review-Text": ["Good review"],
        "Customer-ID": ["r1"],
        "Product-ID": ["P9"],
        "Review-Date": ["2024-04-01"],
        "Stars": ["5"],
    })
    normalized = normalize_column_names(frame)
    assert normalized["text"].iloc[0] == "Good review"
    assert normalized["user_id"].iloc[0] == "r1"
    assert normalized["asin"].iloc[0] == "P9"
    assert normalized["timestamp"].iloc[0] == "2024-04-01"
    assert normalized["rating"].iloc[0] == "5"


def test_duplicate_canonical_columns_are_rejected():
    frame = pd.DataFrame({
        "TEXT": ["first"],
        "review": ["second"],
    })
    with pytest.raises(PipelineValidationError, match="duplicate canonical column 'text'"):
        normalize_column_names(frame)


def test_missing_required_review_text_column():
    with pytest.raises(PipelineValidationError, match="review text"):
        prepare_application_frame(pd.DataFrame({"user_id": ["u1"]}))


def test_empty_csv():
    with pytest.raises(PipelineValidationError, match="no review rows"):
        prepare_application_frame(pd.DataFrame())


def test_missing_and_empty_review_text():
    frame = pd.DataFrame({"text": [None, "", "   "]})
    with pytest.raises(PipelineValidationError, match="no non-empty"):
        prepare_application_frame(frame)


def test_invalid_timestamps_are_marked_missing_for_graph():
    frame = pd.DataFrame({
        "text": ["one", "two"],
        "user_id": ["u1", "u2"],
        "asin": ["P1", "P1"],
        "timestamp": ["not-a-date", "2024-01-01"],
    })
    prepared = prepare_application_frame(frame)
    assert prepared["timestamp"].isna().sum() == 1
    result = detect_reviewer_groups(prepared)
    assert result["available"] is True


def test_all_invalid_timestamps_make_graph_unavailable():
    frame = pd.DataFrame({
        "text": ["one", "two"],
        "user_id": ["u1", "u2"],
        "asin": ["P1", "P1"],
        "timestamp": ["bad", "also-bad"],
    })
    prepared = prepare_application_frame(frame)
    result = detect_reviewer_groups(prepared)
    assert result["available"] is False
    assert "no valid timestamps" in result["reason"]


def test_missing_graph_metadata_is_reported():
    frame = prepare_application_frame(pd.DataFrame({"text": ["one"]}))
    result = detect_reviewer_groups(frame)
    assert result["available"] is False
    assert "missing graph metadata" in result["reason"]


def test_missing_reviewer_ids_make_graph_unavailable():
    frame = valid_frame()
    frame.loc[0, "user_id"] = None
    result = detect_reviewer_groups(prepare_application_frame(frame))
    assert result["available"] is False
    assert "missing reviewer IDs" in result["reason"]


def test_missing_product_ids_make_graph_unavailable():
    frame = valid_frame()
    frame.loc[0, "asin"] = None
    result = detect_reviewer_groups(prepare_application_frame(frame))
    assert result["available"] is False
    assert "missing product IDs" in result["reason"]


def test_individual_mock_predictions_and_threshold():
    prepared = prepare_application_frame(valid_frame())
    scored = classify_reviews(prepared, threshold=0.5, model_id="mock", score_fn=mock_score)
    assert scored["p_fake"].tolist() == [0.8, 0.2, 0.8]
    assert scored["p_genuine"].tolist() == pytest.approx([0.2, 0.8, 0.2])
    assert scored["predicted_label"].tolist() == ["fake", "genuine", "fake"]


def test_inference_errors_are_not_swallowed():
    def failing_score(texts, model_id, batch_size):
        raise RuntimeError("model runtime failed")

    with pytest.raises(PipelineInferenceError, match="model runtime failed"):
        classify_reviews(valid_frame(), score_fn=failing_score)


def test_non_finite_model_probabilities_are_rejected():
    def bad_score(texts, model_id, batch_size):
        return np.array([0.2, np.nan, 0.8])

    with pytest.raises(PipelineValidationError, match="non-finite"):
        classify_reviews(valid_frame(), score_fn=bad_score)


def test_incorrect_model_output_length_is_rejected():
    def short_score(texts, model_id, batch_size):
        return np.array([0.2, 0.8])

    with pytest.raises(PipelineValidationError, match="one p_fake value"):
        classify_reviews(valid_frame(), score_fn=short_score)


def test_product_filtering_and_summary():
    result = analyze_application_csv(
        valid_frame(),
        product_id="P1",
        score_fn=mock_score,
    )
    assert result["summary"]["total_reviews"] == 3
    assert result["summary"]["predicted_fake_count"] == 2
    assert result["summary"]["predicted_genuine_count"] == 1
    assert result["summary"]["fake_review_percentage"] == pytest.approx(200 / 3)
    assert len(result["individual_predictions"]) == 3


def test_product_filter_missing_product():
    with pytest.raises(PipelineValidationError, match="product filtering"):
        analyze_application_csv(valid_frame().drop(columns=["asin"]), product_id="P1", score_fn=mock_score)


def test_multi_product_filter_only_scores_selected_product():
    frame = pd.DataFrame({
        "text": ["fake P1", "genuine P1", "fake P2", "genuine P2"],
        "user_id": ["u1", "u2", "u3", "u4"],
        "asin": ["P1", "P1", "P2", "P2"],
        "timestamp": ["2024-01-01"] * 4,
    })
    scored_texts = []

    def recording_score(texts, model_id, batch_size):
        scored_texts.extend(texts)
        return np.array([0.8 if "fake" in text else 0.2 for text in texts])

    result = analyze_application_csv(frame, product_id="P1", score_fn=recording_score)
    assert scored_texts == ["fake P1", "genuine P1"]
    assert {row["asin"] for row in result["individual_predictions"]} == {"P1"}


def test_unknown_product_id_is_rejected():
    with pytest.raises(PipelineValidationError, match="no reviews found for product ID: UNKNOWN"):
        analyze_application_csv(valid_frame(), product_id="UNKNOWN", score_fn=mock_score)


@pytest.mark.parametrize("weight", [-0.01, 1.01, np.inf, np.nan])
def test_invalid_nlp_weights_are_rejected(weight):
    with pytest.raises(PipelineValidationError, match="nlp_weight"):
        analyze_application_csv(valid_frame(), nlp_weight=weight, score_fn=mock_score)


def test_graph_detection_integration():
    frame = prepare_application_frame(valid_frame())
    scored = classify_reviews(frame, score_fn=mock_score)
    result = detect_reviewer_groups(scored, min_size=2, max_size=3)
    assert result["available"] is True


def test_optional_embeddings_are_used_for_graph_analysis():
    scored = classify_reviews(prepare_application_frame(valid_frame()), score_fn=mock_score)

    def embedding_fn(frame, embedder):
        return {
            str(user_id): np.array([1.0, 0.0])
            for user_id in frame["user_id"].unique()
        }

    result = detect_reviewer_groups(
        scored,
        min_size=2,
        max_size=3,
        use_embeddings=True,
        embedder="mock-embedder",
        embedding_fn=embedding_fn,
    )
    assert result["available"] is True
    assert result["embedding_status"] == "available"
    assert result["embedding_warning"] is None


def test_embedding_failure_falls_back_to_behavior_only():
    scored = classify_reviews(prepare_application_frame(valid_frame()), score_fn=mock_score)

    def failing_embedding(frame, embedder):
        raise RuntimeError("embedding service unavailable")

    result = detect_reviewer_groups(
        scored,
        min_size=2,
        max_size=3,
        use_embeddings=True,
        embedding_fn=failing_embedding,
    )
    assert result["available"] is True
    assert result["embedding_status"] == "unavailable"
    assert "behavior-only graph used" in result["embedding_warning"]


def test_nlp_contribution_changes_cluster_score():
    graph = nx.Graph()
    graph.add_edge("u1", "u2", weight=0.5, timing=0.5, text=0.5, overlap=0.5)

    cluster = gr.score_clusters(
        graph,
        [{"u1", "u2"}],
        min_size=2,
        max_size=2,
        user_fake_probabilities={"u1": 0.9, "u2": 0.7},
        nlp_weight=0.3,
    )[0]
    assert cluster.mean_fake_probability == pytest.approx(0.8)
    assert cluster.nlp_contribution == pytest.approx(0.24)
    assert cluster.suspicion == pytest.approx(cluster.graph_suspicion + 0.24)
