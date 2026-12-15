"""Adapters and validation for external, authorized evaluation datasets."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import pandas as pd

TEXT_ALIASES = ("text", "review", "review_text", "content")
USER_ALIASES = ("user_id", "reviewer_id", "customer_id")
PRODUCT_ALIASES = ("product_id", "product", "asin", "business_id", "biz_id")
TIMESTAMP_ALIASES = ("timestamp", "review_date", "date", "review_time")
RATING_ALIASES = ("rating", "stars", "score")
LABEL_ALIASES = ("label", "spam", "is_spam", "fake", "fraud")

CANONICAL_ALIASES = {
    "text": TEXT_ALIASES,
    "user_id": USER_ALIASES,
    "product_id": PRODUCT_ALIASES,
    "timestamp": TIMESTAMP_ALIASES,
    "rating": RATING_ALIASES,
    "label": LABEL_ALIASES,
}


class ExternalDatasetValidationError(ValueError):
    """Raised when an external evaluation dataset cannot be validated safely."""


def clean_column_name(name: Any) -> str:
    """Normalize case, whitespace, and hyphen separators for alias matching."""
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def normalize_external_columns(
    df: pd.DataFrame,
    *,
    text_column: str | None = None,
    user_column: str | None = None,
    product_column: str | None = None,
    timestamp_column: str | None = None,
    rating_column: str | None = None,
    label_column: str | None = None,
) -> pd.DataFrame:
    """Normalize aliases while preserving every original column."""
    if df is None:
        raise ExternalDatasetValidationError("dataset is None")

    out = df.copy()
    explicit = {
        "text": text_column,
        "user_id": user_column,
        "product_id": product_column,
        "timestamp": timestamp_column,
        "rating": rating_column,
        "label": label_column,
    }

    for canonical, aliases in CANONICAL_ALIASES.items():
        source = explicit.get(canonical)
        if source is not None:
            if source not in out.columns:
                raise ExternalDatasetValidationError(
                    f"explicit {canonical} column '{source}' is missing"
                )
            out[canonical] = out[source]
            continue
        else:
            sources = [
                str(column)
                for column in out.columns
                if clean_column_name(column) in aliases
            ]
            sources = list(dict.fromkeys(sources))

        if len(sources) > 1:
            raise ExternalDatasetValidationError(
                f"duplicate canonical column '{canonical}': " + ", ".join(sources)
            )
        if len(sources) == 1 and canonical not in out.columns:
            out[canonical] = out[sources[0]]

    return out


def normalize_text(text: Any) -> str:
    """Normalize text for duplicate detection only; never alter original text."""
    if text is None or pd.isna(text):
        return ""
    return re.sub(r"\W+", " ", str(text).lower()).strip()


def validate_binary_label_mapping(label_mapping: Mapping[Any, int] | None) -> dict[Any, int]:
    """Validate an explicit external-label-to-binary-label mapping."""
    if not isinstance(label_mapping, Mapping) or not label_mapping:
        raise ExternalDatasetValidationError(
            "an explicit label_mapping is required; label polarity is never guessed"
        )

    mapped = {}
    for key, value in label_mapping.items():
        text_value = str(value).strip()
        if text_value not in ("0", "1"):
            raise ExternalDatasetValidationError(
                "label_mapping values must map to exactly 0 (genuine) or 1 (fake)"
            )
        mapped[key] = int(text_value)
    invalid = {value for value in mapped.values() if value not in (0, 1)}
    if invalid:
        raise ExternalDatasetValidationError(
            "label_mapping values must map to exactly 0 (genuine) or 1 (fake)"
        )
    mapped_values = set(mapped.values())
    if 0 not in mapped_values or 1 not in mapped_values:
        raise ExternalDatasetValidationError(
            "label_mapping must contain mappings for both genuine (0) and fake (1)"
        )
    return mapped


def map_binary_labels(
    labels: Iterable[Any],
    label_mapping: Mapping[Any, int],
) -> pd.Series:
    """Map external labels explicitly and report unmapped values."""
    values = pd.Series(list(labels))
    key_mapping = validate_binary_label_mapping(label_mapping)
    normalized_mapping = {
        str(key).strip().lower(): value
        for key, value in key_mapping.items()
    }

    def lookup(value: Any) -> int | None:
        if value is None or pd.isna(value):
            return None
        return normalized_mapping.get(str(value).strip().lower())

    mapped = values.map(lookup)
    unmapped = sorted(
        {
            str(value)
            for value in values[pd.isna(mapped)].dropna().unique()
        }
    )
    if unmapped:
        raise ExternalDatasetValidationError(
            "label_mapping does not cover external label value(s): " + ", ".join(unmapped)
        )
    if mapped.isna().any():
        raise ExternalDatasetValidationError("label mapping produced missing binary labels")
    return mapped.astype(int)


def load_external_dataset(
    source: str | Path | pd.DataFrame,
    *,
    label_mapping: Mapping[Any, int] | None,
    text_column: str | None = None,
    user_column: str | None = None,
    product_column: str | None = None,
    timestamp_column: str | None = None,
    rating_column: str | None = None,
    label_column: str | None = None,
) -> dict[str, Any]:
    """Prepare an external evaluation dataset without discarding records."""
    if isinstance(source, pd.DataFrame):
        raw = source.copy()
    else:
        path = Path(source)
        if not path.is_file():
            raise ExternalDatasetValidationError(f"external dataset does not exist: {path}")
        if path.suffix.lower() != ".csv":
            raise ExternalDatasetValidationError(
                "external dataset input must be a CSV file in this adapter"
            )
        try:
            raw = pd.read_csv(path)
        except pd.errors.EmptyDataError as exc:
            raise ExternalDatasetValidationError("external CSV file is empty") from exc
        except Exception as exc:
            raise ExternalDatasetValidationError(
                f"could not read external CSV file: {exc}"
            ) from exc

    if raw is None or raw.empty:
        raise ExternalDatasetValidationError("external dataset is empty and contains no records")

    frame = normalize_external_columns(
        raw,
        text_column=text_column,
        user_column=user_column,
        product_column=product_column,
        timestamp_column=timestamp_column,
        rating_column=rating_column,
        label_column=label_column,
    )

    missing_required = [column for column in ("text", "label") if column not in frame.columns]
    if missing_required:
        raise ExternalDatasetValidationError(
            "missing required external dataset column(s): " + ", ".join(missing_required)
        )

    mapping = validate_binary_label_mapping(label_mapping)
    frame["label"] = map_binary_labels(frame["label"].tolist(), mapping)

    if "rating" in frame.columns:
        frame["rating"] = pd.to_numeric(frame["rating"], errors="coerce")

    invalid_timestamp_count = 0
    if "timestamp" in frame.columns:
        parsed = pd.to_datetime(
            frame["timestamp"],
            errors="coerce",
            utc=True,
            format="mixed",
        )
        invalid_timestamp_count = int(parsed.isna().sum())
        frame["timestamp"] = parsed

    def missing_text_count() -> int:
        if "text" not in frame.columns:
            return int(len(frame))
        text = frame["text"].fillna("").astype(str).str.strip()
        return int(text.eq("").sum())

    def missing_column_count(column: str) -> int:
        if column not in frame.columns:
            return int(len(frame))
        values = frame[column]
        if column in ("user_id", "product_id"):
            missing = values.isna() | values.fillna("").astype(str).str.strip().eq("")
            return int(missing.sum())
        return int(values.isna().sum())

    exact_duplicate_count = 0
    normalized_duplicate_count = 0
    exact_duplicate_rows = 0
    normalized_duplicate_rows = 0
    if "text" in frame.columns:
        exact_values = frame["text"].fillna("").astype(str)
        exact_values = exact_values[exact_values.str.strip().ne("")]
        exact_duplicate_mask = exact_values.duplicated(keep=False)
        exact_duplicate_rows = int(exact_duplicate_mask.sum())
        exact_duplicate_count = int(exact_values[exact_duplicate_mask].nunique())

        normalized_values = exact_values.map(normalize_text)
        normalized_values = normalized_values[normalized_values.ne("")]
        normalized_duplicate_mask = normalized_values.duplicated(keep=False)
        normalized_duplicate_rows = int(normalized_duplicate_mask.sum())
        normalized_duplicate_count = int(normalized_values[normalized_duplicate_mask].nunique())

    class_counts = (
        frame["label"].value_counts().sort_index().to_dict()
        if "label" in frame.columns
        else {}
    )

    return {
        "data": frame,
        "class_counts": {int(key): int(value) for key, value in class_counts.items()},
        "missing": {
            "text": missing_text_count(),
            "reviewer_ids": missing_column_count("user_id"),
            "product_ids": missing_column_count("product_id"),
            "timestamps": (
                invalid_timestamp_count
                if "timestamp" in frame.columns
                else int(len(frame))
            ),
        },
        "duplicates": {
            "exact_duplicate_text_groups": int(exact_duplicate_count),
            "exact_duplicate_text_rows": exact_duplicate_rows,
            "normalized_duplicate_text_groups": int(normalized_duplicate_count),
            "normalized_duplicate_text_rows": normalized_duplicate_rows,
        },
        "record_count": int(len(frame)),
    }
