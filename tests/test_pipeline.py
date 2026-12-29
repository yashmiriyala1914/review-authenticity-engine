import io

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from fraudscope import graph as gr
from fraudscope.config import (
    MAX_CSV_ROWS,
    MAX_GRAPH_CANDIDATE_PAIRS,
    MAX_GRAPH_EDGES,
    MAX_GRAPH_USERS,
    MAX_UPLOAD_BYTES,
)
from fraudscope.pipeline import (
    PipelineInferenceError,
    PipelineValidationError,
    _get_sentence_transformer,
    analyze_application_csv,
    build_application_user_embeddings,
    classify_reviews,
    detect_reviewer_groups,
    load_application_csv,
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


def test_csv_upload_limits_constants():
    assert MAX_UPLOAD_BYTES == 5 * 1024 * 1024
    assert MAX_CSV_ROWS == 2000


def test_load_application_csv_valid_file(tmp_path):
    csv_path = tmp_path / "valid.csv"
    valid_frame().to_csv(csv_path, index=False)
    loaded = load_application_csv(csv_path)
    assert list(loaded["text"]) == ["fake template review", "genuine purchase review", "fake again"]


def test_load_application_csv_rejects_oversized_file(tmp_path, monkeypatch):
    csv_path = tmp_path / "too_large.csv"
    csv_path.write_text("text\nhello world\n", encoding="utf-8")
    monkeypatch.setattr("fraudscope.pipeline.MAX_UPLOAD_BYTES", 5)

    with pytest.raises(PipelineValidationError, match="upload limit"):
        load_application_csv(csv_path)


def test_load_application_csv_rejects_row_limit_before_inference(tmp_path):
    csv_path = tmp_path / "too_many_rows.csv"
    frame = pd.DataFrame({"text": [f"review {i}" for i in range(MAX_CSV_ROWS + 1)]})
    frame.to_csv(csv_path, index=False)

    called = False

    def fail_if_called(texts, model_id, batch_size):
        nonlocal called
        called = True
        return np.zeros(len(texts))

    with pytest.raises(PipelineValidationError, match="row limit"):
        analyze_application_csv(csv_path, score_fn=fail_if_called)
    assert called is False


def test_prepare_application_frame_enforces_row_limit():
    oversized = pd.DataFrame({"text": [f"review {i}" for i in range(MAX_CSV_ROWS + 1)]})
    with pytest.raises(PipelineValidationError, match="row limit"):
        prepare_application_frame(oversized)

    at_limit = pd.DataFrame({"text": [f"review {i}" for i in range(MAX_CSV_ROWS)]})
    prepared = prepare_application_frame(at_limit)
    assert len(prepared) == MAX_CSV_ROWS


def test_prepare_application_frame_normalizes_identifiers_and_preserves_missing():
    frame = pd.DataFrame({
        "text": ["r1", "r2", "r3"],
        "user_id": [101, "  u2  ", None],
        "asin": [999, "  P1  ", float("nan")],
        "timestamp": ["2024-01-01", "2024-01-02", "2024-01-03"],
        "rating": [5, 4, 3],
    })
    prepared = prepare_application_frame(frame)
    assert prepared["user_id"].iloc[0] == "101"
    assert prepared["user_id"].iloc[1] == "u2"
    assert pd.isna(prepared["user_id"].iloc[2])
    assert prepared["asin"].iloc[0] == "999"
    assert prepared["asin"].iloc[1] == "P1"
    assert pd.isna(prepared["asin"].iloc[2])
    assert list(prepared["text"]) == ["r1", "r2", "r3"]
    assert list(prepared["rating"]) == [5, 4, 3]


def test_numeric_ids_match_reviewer_fake_probabilities_in_graph():
    frame = pd.DataFrame({
        "text": ["fake review 1", "fake review 2", "fake review 3", "fake review 4"],
        "user_id": [101, 102, 103, 104],
        "asin": [555, 555, 555, 555],
        "timestamp": [
            "2024-01-01T00:00:00Z",
            "2024-01-01T00:05:00Z",
            "2024-01-01T00:10:00Z",
            "2024-01-01T00:15:00Z",
        ],
    })
    result = analyze_application_csv(
        frame,
        nlp_weight=0.3,
        score_fn=mock_score,
        min_group_size=4,
    )
    groups = result["group_detection"]["groups"]
    assert len(groups) == 1
    assert groups[0]["reviewers"] == ["101", "102", "103", "104"]
    assert groups[0]["mean_fake_probability"] == pytest.approx(0.8)
    assert groups[0]["nlp_contribution"] == pytest.approx(0.24)


def test_graph_resource_limit_constants():
    assert MAX_GRAPH_USERS == 2000
    assert MAX_GRAPH_CANDIDATE_PAIRS == 50000
    assert MAX_GRAPH_EDGES == 25000


def test_detect_reviewer_groups_checks_max_users_before_embeddings(monkeypatch):
    monkeypatch.setattr("fraudscope.pipeline.MAX_GRAPH_USERS", 3)
    frame = pd.DataFrame({
        "text": ["r1", "r2", "r3", "r4"],
        "user_id": ["u1", "u2", "u3", "u4"],
        "asin": ["P1", "P1", "P1", "P1"],
        "timestamp": ["2024-01-01T00:00:00Z"] * 4,
    })

    embed_called = False

    def fail_if_called(df, embedder):
        nonlocal embed_called
        embed_called = True
        return {}

    result = detect_reviewer_groups(
        prepare_application_frame(frame),
        use_embeddings=True,
        embedding_fn=fail_if_called,
    )
    assert embed_called is False
    assert result["available"] is False
    assert "unique reviewer count" in result["reason"]
    assert result["groups"] == []


def test_analyze_application_csv_preserves_predictions_when_graph_limits_exceeded(monkeypatch):
    monkeypatch.setattr("fraudscope.pipeline.MAX_GRAPH_EDGES", 2)
    frame = pd.DataFrame({
        "text": ["fake 1", "genuine 2", "fake 3", "genuine 4"],
        "user_id": ["u1", "u2", "u3", "u4"],
        "asin": ["P1", "P1", "P1", "P1"],
        "timestamp": ["2024-01-01T00:00:00Z"] * 4,
    })
    result = analyze_application_csv(frame, score_fn=mock_score)
    assert result["summary"]["total_reviews"] == 4
    assert len(result["individual_predictions"]) == 4
    assert result["group_detection"]["available"] is False
    assert "graph edge count" in result["group_detection"]["reason"]
    assert result["group_detection"]["groups"] == []
    assert result["suspicious_reviewer_groups"] == []

    monkeypatch.setattr("fraudscope.pipeline.MAX_GRAPH_EDGES", 25000)
    monkeypatch.setattr("fraudscope.pipeline.MAX_GRAPH_CANDIDATE_PAIRS", 2)
    pair_limited = analyze_application_csv(frame, score_fn=mock_score)
    assert len(pair_limited["individual_predictions"]) == 4
    assert pair_limited["group_detection"]["available"] is False
    assert "candidate reviewer pair count" in pair_limited["group_detection"]["reason"]


def test_sentence_transformer_is_cached_across_calls(monkeypatch):
    import sentence_transformers

    init_calls = []

    class _FakeSentenceTransformer:
        def __init__(self, model_name):
            init_calls.append(model_name)

        def encode(self, texts, batch_size=128, show_progress_bar=False):
            assert batch_size == 128
            assert show_progress_bar is False
            return np.ones((len(texts), 4), dtype=float)

    _get_sentence_transformer.cache_clear()
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _FakeSentenceTransformer)
    try:
        m1 = _get_sentence_transformer("all-MiniLM-L6-v2")
        m2 = _get_sentence_transformer("all-MiniLM-L6-v2")
        assert m1 is m2
        assert init_calls == ["all-MiniLM-L6-v2"]

        df = pd.DataFrame({"user_id": ["u1", "u2"], "text": ["hello", "world"]})
        emb1 = build_application_user_embeddings(df, embedder="all-MiniLM-L6-v2")
        emb2 = build_application_user_embeddings(df, embedder="all-MiniLM-L6-v2")
        assert init_calls == ["all-MiniLM-L6-v2"]
        assert np.allclose(emb1["u1"], np.ones(4))
        assert np.allclose(emb2["u2"], np.ones(4))
    finally:
        _get_sentence_transformer.cache_clear()


def test_build_application_user_embeddings_deduplicates_texts_with_per_review_weighting(monkeypatch):
    import sentence_transformers

    encoded_batches = []
    lookup = {
        "dup": np.array([1.0, 0.0]),
        "unique": np.array([0.0, 1.0]),
        "None": np.array([0.5, 0.5]),
        "nan": np.array([0.25, 0.75]),
        "": np.array([0.0, 0.0]),
    }

    class _FakeEncoder:
        def __init__(self, model_name):
            pass

        def encode(self, texts, batch_size=128, show_progress_bar=False):
            assert batch_size == 128
            assert show_progress_bar is False
            encoded_batches.append(list(texts))
            return np.vstack([lookup[t] for t in texts])

    _get_sentence_transformer.cache_clear()
    monkeypatch.setattr(sentence_transformers, "SentenceTransformer", _FakeEncoder)
    try:
        empty_df = pd.DataFrame({"user_id": pd.Series(dtype=str), "text": pd.Series(dtype=str)})
        assert build_application_user_embeddings(empty_df) == {}
        assert encoded_batches == []

        df = pd.DataFrame({
            "user_id": ["u1", "u1", "u1", "u2", "u3", "u3", "u3"],
            "text": ["dup", "dup", "unique", "dup", None, float("nan"), ""],
        })
        result = build_application_user_embeddings(df)
        assert encoded_batches == [["dup", "unique", "None", "nan", ""]]
        assert np.allclose(result["u1"], (2 * lookup["dup"] + lookup["unique"]) / 3)
        assert np.allclose(result["u2"], lookup["dup"])
        assert np.allclose(result["u3"], (lookup["None"] + lookup["nan"] + lookup[""]) / 3)
    finally:
        _get_sentence_transformer.cache_clear()


def test_analyze_application_csv_projects_only_safe_prediction_columns():
    frame = pd.DataFrame({
        "review_text": ["fake review", "genuine review"],
        "reviewer_id": ["u1", "u2"],
        "product_id": ["P1", "P1"],
        "review_date": ["2024-01-01", "2024-01-02"],
        "stars": [5, 4],
        "label": [1, 0],
        "tier": [3, 0],
        "extra_col": ["drop me", "drop me too"],
    })
    result = analyze_application_csv(frame, threshold=0.5, score_fn=mock_score)
    rows = result["individual_predictions"]
    assert len(rows) == 2
    expected_order = [
        "text",
        "p_fake",
        "p_genuine",
        "predicted_label",
        "classification_threshold",
        "user_id",
        "asin",
        "timestamp",
        "rating",
    ]
    assert list(rows[0].keys()) == expected_order
    assert rows[0]["p_fake"] == pytest.approx(0.8)
    assert rows[0]["p_genuine"] == pytest.approx(0.2)
    assert rows[0]["predicted_label"] == "fake"
    assert rows[1]["predicted_label"] == "genuine"
    for forbidden in ("review_text", "reviewer_id", "product_id", "review_date", "stars", "label", "tier", "extra_col"):
        assert forbidden not in rows[0]


def test_analyze_application_csv_projection_with_optional_columns_absent():
    frame = pd.DataFrame({
        "text": ["fake review", "genuine review"],
        "label": [1, 0],
        "extra": ["x", "y"],
    })
    result = analyze_application_csv(frame, threshold=0.5, score_fn=mock_score)
    rows = result["individual_predictions"]
    assert list(rows[0].keys()) == [
        "text",
        "p_fake",
        "p_genuine",
        "predicted_label",
        "classification_threshold",
    ]
    assert rows[0]["p_fake"] == pytest.approx(0.8)
    assert rows[1]["p_fake"] == pytest.approx(0.2)
    assert result["group_detection"]["available"] is False


def test_classify_reviews_deduplicates_texts_and_preserves_rows():
    seen_calls = []

    def recording_score(texts, model_id, batch_size):
        seen_calls.append((list(texts), model_id, batch_size))
        score_map = {"dup fake": 0.9, "unique genuine": 0.1, "other fake": 0.75}
        return np.array([score_map[t] for t in texts])

    frame = pd.DataFrame(
        {
            "text": ["dup fake", "unique genuine", "dup fake", "other fake", "unique genuine"],
            "user_id": ["u1", "u2", "u3", "u4", "u5"],
            "asin": ["P1", "P1", "P2", "P2", "P3"],
            "rating": [5.0, 4.0, 5.0, 1.0, 4.0],
        },
        index=[10, 20, 30, 40, 50],
    )
    scored = classify_reviews(frame, threshold=0.5, model_id="m1", score_fn=recording_score, batch_size=16)

    assert seen_calls == [(["dup fake", "unique genuine", "other fake"], "m1", 16)]
    assert list(scored.index) == [10, 20, 30, 40, 50]
    assert scored["user_id"].tolist() == ["u1", "u2", "u3", "u4", "u5"]
    assert scored["asin"].tolist() == ["P1", "P1", "P2", "P2", "P3"]
    assert scored["p_fake"].tolist() == pytest.approx([0.9, 0.1, 0.9, 0.75, 0.1])
    assert scored["p_genuine"].tolist() == pytest.approx([0.1, 0.9, 0.1, 0.25, 0.9])
    assert scored["predicted_label"].tolist() == ["fake", "genuine", "fake", "fake", "genuine"]


def test_classify_reviews_handles_empty_dataframe():
    called = False

    def fail_if_called(texts, model_id, batch_size):
        nonlocal called
        called = True
        return np.zeros(len(texts))

    empty = pd.DataFrame({"text": pd.Series(dtype=str), "user_id": pd.Series(dtype=str)})
    scored = classify_reviews(empty, threshold=0.5, score_fn=fail_if_called)
    assert called is False
    assert scored.empty
    assert list(scored.columns) == [
        "text",
        "user_id",
        "p_fake",
        "p_genuine",
        "predicted_label",
        "classification_threshold",
    ]


def test_detect_reviewer_groups_skips_redundant_utc_datetime_conversion(monkeypatch):
    prepared = prepare_application_frame(valid_frame())
    assert isinstance(prepared["timestamp"].dtype, pd.DatetimeTZDtype)

    orig_to_datetime = pd.to_datetime
    mixed_calls = []

    def tracking_to_datetime(*args, **kwargs):
        if kwargs.get("format") == "mixed":
            mixed_calls.append(kwargs)
        return orig_to_datetime(*args, **kwargs)

    monkeypatch.setattr(pd, "to_datetime", tracking_to_datetime)
    res_utc = detect_reviewer_groups(prepared, min_size=2, max_size=3)
    assert res_utc["available"] is True
    assert mixed_calls == []

    # NaT timestamps in already-UTC columns still work without re-parsing.
    with_nat = prepared.copy()
    with_nat.loc[0, "timestamp"] = pd.NaT
    res_nat = detect_reviewer_groups(with_nat, min_size=2, max_size=3)
    assert res_nat["available"] is True
    assert mixed_calls == []

    # Raw string and naive datetime inputs still trigger UTC conversion cleanly.
    raw_strings = pd.DataFrame({
        "user_id": ["u1", "u2"],
        "asin": ["P1", "P1"],
        "timestamp": ["2024-01-01T00:00:00", "2024-01-01T01:00:00"],
    })
    assert detect_reviewer_groups(raw_strings, min_size=2, max_size=3)["available"] is True
    assert len(mixed_calls) == 1

    naive_dt = pd.DataFrame({
        "user_id": ["u1", "u2"],
        "asin": ["P1", "P1"],
        "timestamp": orig_to_datetime(["2024-01-01", "2024-01-01"]),
    })
    assert detect_reviewer_groups(naive_dt, min_size=2, max_size=3)["available"] is True
    assert len(mixed_calls) == 2


def test_detect_reviewer_groups_review_counts_match_across_multiple_clusters():
    t0 = pd.Timestamp("2024-01-01T00:00:00Z")
    # Two separate product rings where reviewers post multiple reviews each.
    rows = []
    for u, extra_reviews in [("a1", 2), ("a2", 1), ("a3", 1), ("a4", 3)]:
        for r in range(extra_reviews):
            rows.append({"user_id": u, "asin": "PA", "timestamp": t0 + pd.Timedelta(minutes=r), "p_fake": 0.9})
    for u, extra_reviews in [("b1", 1), ("b2", 2), ("b3", 1), ("b4", 2)]:
        for r in range(extra_reviews):
            rows.append({"user_id": u, "asin": "PB", "timestamp": t0 + pd.Timedelta(days=10, minutes=r), "p_fake": 0.2})

    df = pd.DataFrame(rows)
    res = detect_reviewer_groups(df, min_size=4, max_size=10, nlp_weight=0.3)
    assert res["available"] is True
    assert len(res["groups"]) == 2
    by_members = {frozenset(g["reviewers"]): g for g in res["groups"]}
    assert by_members[frozenset(["a1", "a2", "a3", "a4"])]["review_count"] == 7
    assert by_members[frozenset(["b1", "b2", "b3", "b4"])]["review_count"] == 6


@pytest.mark.parametrize("text_col", ["text", "review_text", "review", "content"])
def test_text_aliases_survive_double_normalization_and_full_analysis(text_col):
    raw = pd.DataFrame({
        "review_id": [1, 2],
        "product_id": ["P1", "P1"],
        "reviewer_id": ["u1", "u2"],
        "rating": [5, 4],
        "timestamp": ["2025-01-01T00:00:00Z", "2025-01-01T01:00:00Z"],
        text_col: ["fake review", "genuine review"],
    })
    prepared = prepare_application_frame(raw)
    assert "text" in prepared.columns
    assert "review_id" in prepared.columns
    if text_col != "text":
        assert text_col not in prepared.columns

    # Second normalization inside analyze_application_csv must be idempotent.
    result = analyze_application_csv(source=prepared, score_fn=mock_score)
    assert result["summary"]["total_reviews"] == 2
    assert [r["predicted_label"] for r in result["individual_predictions"]] == ["fake", "genuine"]


def test_genuinely_conflicting_text_aliases_still_raise():
    raw = pd.DataFrame({
        "review_text": ["first"],
        "text": ["second"],
    })
    with pytest.raises(PipelineValidationError, match="duplicate canonical column 'text'"):
        prepare_application_frame(raw)


def test_load_application_csv_utf8(tmp_path):
    csv_path = tmp_path / "utf8.csv"
    csv_path.write_bytes("text,user_id\nCafé review — great!,u1\n".encode())
    frame = load_application_csv(csv_path)
    assert frame.iloc[0]["text"] == "Café review — great!"
    assert frame.iloc[0]["user_id"] == "u1"


def test_load_application_csv_utf8_bom(tmp_path):
    csv_path = tmp_path / "utf8_bom.csv"
    csv_path.write_bytes("text,user_id\nGreat phone,u1\n".encode("utf-8-sig"))
    frame = load_application_csv(csv_path)
    assert list(frame.columns) == ["text", "user_id"]
    assert frame.iloc[0]["text"] == "Great phone"


def test_load_application_csv_cp1252(tmp_path):
    csv_path = tmp_path / "cp1252.csv"
    text = "It’s a café favorite — 100% genuine!"
    csv_path.write_bytes(f"text,user_id\n\"{text}\",u1\n".encode("cp1252"))
    frame = load_application_csv(csv_path)
    assert frame.iloc[0]["text"] == text
    assert "\ufffd" not in frame.iloc[0]["text"]


def test_load_application_csv_unsupported_encoding_raises_clear_error(tmp_path):
    csv_path = tmp_path / "bad_encoding.csv"
    csv_path.write_bytes(b"text\n\x81\x8d\x8f\n")
    with pytest.raises(PipelineValidationError, match="resave the file as UTF-8"):
        load_application_csv(csv_path)

