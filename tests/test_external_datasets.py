import pandas as pd
import pytest

from fraudscope.external_datasets import (
    ExternalDatasetValidationError,
    load_external_dataset,
)


def synthetic_yelpchi_frame():
    return pd.DataFrame({
        "review_text": ["Good meal", "Avoid this place", "Excellent service"],
        "reviewer_id": ["u1", "u2", "u1"],
        "business_id": ["b1", "b1", "b2"],
        "review_date": ["2024-01-01", "2024-01-02", "not-a-date"],
        "stars": [5, 1, 4],
        "spam": ["legitimate", "filtered", "legitimate"],
    })


def test_canonical_aliases_and_explicit_label_mapping():
    result = load_external_dataset(
        synthetic_yelpchi_frame(),
        label_mapping={"legitimate": 0, "filtered": 1},
    )
    frame = result["data"]
    assert frame["text"].tolist() == ["Good meal", "Avoid this place", "Excellent service"]
    assert frame["user_id"].tolist() == ["u1", "u2", "u1"]
    assert frame["product_id"].tolist() == ["b1", "b1", "b2"]
    assert frame["label"].tolist() == [0, 1, 0]
    assert result["class_counts"] == {0: 2, 1: 1}
    assert str(frame["timestamp"].dtype).startswith("datetime64")


def test_original_columns_are_preserved():
    raw = synthetic_yelpchi_frame()
    result = load_external_dataset(
        raw,
        label_mapping={"legitimate": 0, "filtered": 1},
    )
    for column in raw.columns:
        assert column in result["data"].columns


def test_explicit_column_names_override_aliases():
    raw = pd.DataFrame({
        "body": ["Review"],
        "account": ["r1"],
        "merchant": ["m1"],
        "posted": ["2024-01-01"],
        "score": [5],
        "flag": ["fake"],
    })
    result = load_external_dataset(
        raw,
        label_mapping={"genuine": 0, "fake": 1},
        text_column="body",
        user_column="account",
        product_column="merchant",
        timestamp_column="posted",
        rating_column="score",
        label_column="flag",
    )
    assert result["data"]["text"].iloc[0] == "Review"
    assert result["data"]["label"].iloc[0] == 1


def test_mixed_case_spaces_and_hyphens_aliases():
    raw = pd.DataFrame({
        "Review-Text": ["One"],
        "Customer-ID": ["u1"],
        "Business-ID": ["b1"],
        "Review-Date": ["2024-01-01"],
        "Stars": [5],
        "Is-Spam": [1],
    })
    result = load_external_dataset(raw, label_mapping={0: 0, 1: 1})
    frame = result["data"]
    assert frame["text"].iloc[0] == "One"
    assert frame["user_id"].iloc[0] == "u1"
    assert frame["product_id"].iloc[0] == "b1"


def test_duplicate_canonical_aliases_are_rejected():
    raw = pd.DataFrame({
        "text": ["One"],
        "review": ["Two"],
        "label": [0],
    })
    with pytest.raises(ExternalDatasetValidationError, match="duplicate canonical column 'text'"):
        load_external_dataset(raw, label_mapping={0: 0, 1: 1})


@pytest.mark.parametrize("mapping", [None, {}, {"fake": 1}, {1: "fake"}])
def test_label_mapping_must_be_explicit_and_binary(mapping):
    raw = pd.DataFrame({"text": ["One"], "label": ["fake"]})
    with pytest.raises(ExternalDatasetValidationError):
        load_external_dataset(raw, label_mapping=mapping)


def test_unmapped_label_values_are_rejected():
    raw = pd.DataFrame({"text": ["One", "Two"], "label": ["fake", "unknown"]})
    with pytest.raises(ExternalDatasetValidationError, match="unknown"):
        load_external_dataset(raw, label_mapping={"fake": 1, "genuine": 0})


def test_missing_required_text_or_label_columns():
    with pytest.raises(ExternalDatasetValidationError, match="text"):
        load_external_dataset(pd.DataFrame({"label": ["fake"]}), label_mapping={"fake": 1, "genuine": 0})
    with pytest.raises(ExternalDatasetValidationError, match="label"):
        load_external_dataset(pd.DataFrame({"text": ["One"]}), label_mapping={"fake": 1, "genuine": 0})


def test_empty_csv_and_missing_file():
    with pytest.raises(ExternalDatasetValidationError, match="empty"):
        load_external_dataset(
            pd.DataFrame(),
            label_mapping={"fake": 1, "genuine": 0},
        )
    with pytest.raises(ExternalDatasetValidationError, match="does not exist"):
        load_external_dataset("missing.csv", label_mapping={"fake": 1, "genuine": 0})


def test_invalid_timestamps_are_preserved_and_counted():
    raw = pd.DataFrame({
        "text": ["One", "Two"],
        "label": ["genuine", "fake"],
        "timestamp": ["2024-01-01", "not-a-date"],
    })
    result = load_external_dataset(
        raw,
        label_mapping={"genuine": 0, "fake": 1},
    )
    assert len(result["data"]) == 2
    assert result["data"]["timestamp"].isna().sum() == 1
    assert result["missing"]["timestamps"] == 1


def test_missing_metadata_counts_are_reported():
    raw = pd.DataFrame({
        "text": ["One", "", None],
        "label": ["genuine", "fake", "genuine"],
        "user_id": ["u1", None, ""],
        "product_id": ["p1", "p2", None],
    })
    result = load_external_dataset(
        raw,
        label_mapping={"genuine": 0, "fake": 1},
    )
    assert len(result["data"]) == 3
    assert result["missing"]["text"] == 2
    assert result["missing"]["reviewer_ids"] == 2
    assert result["missing"]["product_ids"] == 1
    assert result["missing"]["timestamps"] == 3


def test_exact_and_normalized_duplicate_text_detection():
    raw = pd.DataFrame({
        "text": [
            "Great Product!",
            "Great Product!",
            "great product",
            "A genuinely different review",
        ],
        "label": ["genuine", "fake", "genuine", "fake"],
    })
    result = load_external_dataset(
        raw,
        label_mapping={"genuine": 0, "fake": 1},
    )
    duplicates = result["duplicates"]
    assert duplicates["exact_duplicate_text_groups"] == 1
    assert duplicates["exact_duplicate_text_rows"] == 2
    assert duplicates["normalized_duplicate_text_groups"] == 1
    assert duplicates["normalized_duplicate_text_rows"] == 3


def test_records_are_never_silently_removed():
    raw = pd.DataFrame({
        "text": ["One", "", "Three"],
        "user_id": ["u1", None, "u3"],
        "product_id": ["p1", "p2", None],
        "timestamp": ["2024-01-01", "bad", "2024-01-03"],
        "label": ["genuine", "fake", "genuine"],
    })
    result = load_external_dataset(
        raw,
        label_mapping={"genuine": 0, "fake": 1},
    )
    assert len(result["data"]) == 3
    assert result["record_count"] == 3


def test_csv_loading(tmp_path):
    csv_path = tmp_path / "external.csv"
    csv_path.write_text(
        "text,user_id,product_id,timestamp,rating,label\n"
        "Good,u1,p1,2024-01-01,5,genuine\n"
        "Bad,u2,p1,2024-01-02,1,fake\n",
        encoding="utf-8",
    )
    result = load_external_dataset(
        csv_path,
        label_mapping={"genuine": 0, "fake": 1},
    )
    assert result["record_count"] == 2


def test_non_binary_numeric_label_mapping_is_rejected():
    raw = pd.DataFrame({"text": ["One"], "label": [2]})
    with pytest.raises(ExternalDatasetValidationError):
        load_external_dataset(raw, label_mapping={0: 0, 1: 1, 2: 2})
