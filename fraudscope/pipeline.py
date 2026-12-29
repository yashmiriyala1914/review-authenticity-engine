"""Application CSV pipeline for individual and coordinated review detection."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from . import graph as gr
from .config import (
    MAX_CSV_ROWS,
    MAX_GRAPH_CANDIDATE_PAIRS,
    MAX_GRAPH_EDGES,
    MAX_GRAPH_USERS,
    MAX_UPLOAD_BYTES,
    MODEL_ID,
)

TEXT_ALIASES = ("text", "review", "review_text", "content")
USER_ALIASES = ("user_id", "reviewer_id", "customer_id")
PRODUCT_ALIASES = ("asin", "product_id", "product")
TIMESTAMP_ALIASES = ("timestamp", "review_date", "date")
RATING_ALIASES = ("rating", "stars", "score")

ALIAS_MAP = {
    "text": TEXT_ALIASES,
    "user_id": USER_ALIASES,
    "asin": PRODUCT_ALIASES,
    "timestamp": TIMESTAMP_ALIASES,
    "rating": RATING_ALIASES,
}
SAFE_PREDICTION_COLUMNS = (
    "text",
    "p_fake",
    "p_genuine",
    "predicted_label",
    "classification_threshold",
    "user_id",
    "asin",
    "timestamp",
    "rating",
)


CSV_ENCODINGS = ("utf-8-sig", "cp1252")


class PipelineValidationError(ValueError):
    """Raised when uploaded application data cannot be processed."""


class PipelineInferenceError(RuntimeError):
    """Raised when the configured review classifier fails."""


def read_csv_with_encoding_fallback(
    source: str | Path | Any,
    *,
    nrows: int | None = None,
) -> pd.DataFrame:
    """Read a CSV using UTF-8 (with optional BOM) and strict Windows-1252 fallback."""
    start_pos: int | None = None
    if hasattr(source, "seek") and hasattr(source, "tell"):
        try:
            start_pos = source.tell()
        except Exception:
            start_pos = None

    last_error: UnicodeDecodeError | None = None
    for index, encoding in enumerate(CSV_ENCODINGS):
        if index > 0 and start_pos is not None:
            source.seek(start_pos)
        try:
            return pd.read_csv(source, nrows=nrows, encoding=encoding)
        except UnicodeDecodeError as exc:
            last_error = exc

    raise PipelineValidationError(
        "Could not decode CSV file as UTF-8 or Windows-1252. "
        "Please resave the file as UTF-8 CSV and try again."
    ) from last_error


def _clean_column_name(name: Any) -> str:
    return str(name).strip().lower().replace("-", "_").replace(" ", "_")


def _deduplicate_texts(texts: list[str]) -> tuple[list[str], np.ndarray]:
    """Return unique texts in first-seen order and row-to-unique indices."""
    unique_texts: list[str] = []
    text_to_idx: dict[str, int] = {}
    row_to_unique = np.empty(len(texts), dtype=int)
    for i, text in enumerate(texts):
        idx = text_to_idx.get(text)
        if idx is None:
            idx = len(unique_texts)
            text_to_idx[text] = idx
            unique_texts.append(text)
        row_to_unique[i] = idx
    return unique_texts, row_to_unique


def _normalize_identifier_series(series: pd.Series) -> pd.Series:
    """Convert non-missing identifiers to stripped strings while preserving missing values."""
    def _clean(value: Any) -> str | None:
        if pd.isna(value):
            return None
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        text = str(value).strip()
        return text if text else None

    return series.map(_clean)


def normalize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Rename supported aliases to canonical names while preserving all original fields."""
    out = df.copy()
    for canonical, aliases in ALIAS_MAP.items():
        sources = [
            str(column)
            for column in out.columns
            if _clean_column_name(column) in aliases
        ]
        unique_sources = list(dict.fromkeys(sources))
        if len(unique_sources) > 1:
            raise PipelineValidationError(
                f"duplicate canonical column '{canonical}': "
                + ", ".join(unique_sources)
            )
        if len(unique_sources) == 1 and canonical not in out.columns:
            out = out.rename(columns={unique_sources[0]: canonical})
    return out


def load_application_csv(path: str | Path) -> pd.DataFrame:
    """Read and normalize an authorized application CSV."""
    csv_path = Path(path)
    if not csv_path.is_file():
        raise PipelineValidationError(f"CSV file does not exist: {csv_path}")
    if csv_path.suffix.lower() != ".csv":
        raise PipelineValidationError("application input must be a CSV file")
    if csv_path.stat().st_size > MAX_UPLOAD_BYTES:
        max_mb = MAX_UPLOAD_BYTES / (1024 * 1024)
        raise PipelineValidationError(
            f"CSV file exceeds the {max_mb:.0f} MB upload limit"
        )

    try:
        df = read_csv_with_encoding_fallback(csv_path, nrows=MAX_CSV_ROWS + 1)
    except pd.errors.EmptyDataError as exc:
        raise PipelineValidationError("CSV file is empty") from exc
    except PipelineValidationError:
        raise
    except Exception as exc:
        raise PipelineValidationError(f"could not read CSV file: {exc}") from exc
    return prepare_application_frame(df)


def prepare_application_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize an application review frame."""
    if df is None or df.empty:
        raise PipelineValidationError("CSV contains no review rows")
    if len(df) > MAX_CSV_ROWS:
        raise PipelineValidationError(
            f"CSV exceeds the {MAX_CSV_ROWS:,} row limit"
        )

    out = normalize_column_names(df)
    if "text" not in out.columns:
        raise PipelineValidationError(
            "missing review text column; expected one of: " + ", ".join(TEXT_ALIASES)
        )

    out["text"] = out["text"].fillna("").astype(str).str.strip()
    out = out[out["text"] != ""].copy()
    if out.empty:
        raise PipelineValidationError("CSV contains no non-empty review text")

    if "user_id" in out.columns:
        out["user_id"] = _normalize_identifier_series(out["user_id"])

    if "asin" in out.columns:
        out["asin"] = _normalize_identifier_series(out["asin"])

    if "timestamp" in out.columns:
        out["timestamp"] = pd.to_datetime(out["timestamp"], errors="coerce", utc=True, format="mixed")

    if "rating" in out.columns:
        out["rating"] = pd.to_numeric(out["rating"], errors="coerce")

    return out.reset_index(drop=True)


def classify_reviews(
    df: pd.DataFrame,
    threshold: float = 0.5,
    model_id: str = MODEL_ID,
    score_fn: Callable[[list[str], str, int], np.ndarray] | None = None,
    batch_size: int = 32,
) -> pd.DataFrame:
    """Generate individual review probabilities and labels."""
    if not 0.0 <= threshold <= 1.0:
        raise PipelineValidationError("classification threshold must be between 0 and 1")
    if "text" not in df.columns:
        raise PipelineValidationError("review text column is required")

    if score_fn is None:
        from .model import score_fake_probabilities
        score_fn = score_fake_probabilities

    texts = df["text"].astype(str).tolist()
    if not texts:
        out = df.copy()
        empty = np.zeros(0, dtype=float)
        out["p_fake"] = empty
        out["p_genuine"] = empty
        out["predicted_label"] = np.where(empty >= threshold, "fake", "genuine")
        out["classification_threshold"] = float(threshold)
        return out

    unique_texts, row_to_unique = _deduplicate_texts(texts)
    try:
        raw_probabilities = score_fn(unique_texts, model_id, batch_size)
    except Exception as exc:
        raise PipelineInferenceError(
            f"review model inference failed: {exc}"
        ) from exc
    try:
        unique_probabilities = np.asarray(raw_probabilities, dtype=float)
    except (TypeError, ValueError) as exc:
        raise PipelineValidationError("model probabilities must be numeric") from exc
    if unique_probabilities.ndim != 1 or len(unique_probabilities) != len(unique_texts):
        raise PipelineValidationError(
            "model returned an invalid probability array; expected one p_fake value per review"
        )
    if not np.isfinite(unique_probabilities).all():
        raise PipelineValidationError("model returned missing or non-finite fake probabilities")

    unique_probabilities = np.clip(unique_probabilities, 0.0, 1.0)
    probabilities = unique_probabilities[row_to_unique]
    out = df.copy()
    out["p_fake"] = probabilities
    out["p_genuine"] = 1.0 - probabilities
    out["predicted_label"] = np.where(probabilities >= threshold, "fake", "genuine")
    out["classification_threshold"] = float(threshold)
    return out


@lru_cache(maxsize=1)
def _get_sentence_transformer(embedder: str):
    """Lazily load and cache the sentence-embedding model."""
    from sentence_transformers import SentenceTransformer

    return SentenceTransformer(embedder)


def build_application_user_embeddings(
    df: pd.DataFrame,
    embedder: str = "all-MiniLM-L6-v2",
) -> dict[str, np.ndarray]:
    """Build mean reviewer embeddings, matching the existing graph script behavior."""
    texts = df["text"].astype(str).tolist()
    if not texts:
        return {}

    unique_texts, row_to_unique = _deduplicate_texts(texts)

    model = _get_sentence_transformer(embedder)
    embeddings = model.encode(
        unique_texts,
        batch_size=128,
        show_progress_bar=False,
    )
    frame = pd.DataFrame({
        "user_id": df["user_id"].to_numpy(),
        "index": np.arange(len(df)),
    })
    vectors = np.asarray(embeddings)
    if vectors.ndim != 2 or vectors.shape[0] != len(unique_texts):
        raise PipelineInferenceError(
            "sentence embedder returned an invalid embedding array"
        )
    return {
        str(user_id): vectors[row_to_unique[indexes["index"].to_numpy()]].mean(axis=0)
        for user_id, indexes in frame.groupby("user_id")
    }


def detect_reviewer_groups(
    df: pd.DataFrame,
    nlp_weight: float = 0.3,
    edge_threshold: float = 0.15,
    min_size: int = 4,
    max_size: int = 30,
    seed: int = 42,
    use_embeddings: bool = False,
    embedder: str = "all-MiniLM-L6-v2",
    embedding_fn: Callable[[pd.DataFrame, str], Mapping[str, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Run Louvain reviewer graph detection when graph metadata is complete."""
    if not np.isfinite(nlp_weight) or not 0.0 <= nlp_weight <= 1.0:
        raise PipelineValidationError("nlp_weight must be between 0 and 1")

    required = ("user_id", "asin", "timestamp")
    missing = [column for column in required if column not in df.columns]
    if missing:
        return {
            "available": False,
            "reason": "missing graph metadata: " + ", ".join(missing),
            "groups": [],
        }

    graph_df = df.copy()
    if graph_df["user_id"].isna().any() or graph_df["user_id"].astype(str).str.strip().eq("").any():
        return {
            "available": False,
            "reason": "missing reviewer IDs",
            "groups": [],
        }
    if graph_df["asin"].isna().any() or graph_df["asin"].astype(str).str.strip().eq("").any():
        return {
            "available": False,
            "reason": "missing product IDs",
            "groups": [],
        }
    ts_dtype = graph_df["timestamp"].dtype
    if not (isinstance(ts_dtype, pd.DatetimeTZDtype) and str(ts_dtype.tz) == "UTC"):
        graph_df["timestamp"] = pd.to_datetime(
            graph_df["timestamp"], errors="coerce", utc=True, format="mixed"
        )
    if graph_df["timestamp"].notna().sum() == 0:
        return {
            "available": False,
            "reason": "no valid timestamps",
            "groups": [],
        }

    graph_df = graph_df.dropna(subset=list(required)).copy()
    if "p_fake" not in graph_df.columns:
        user_fake_probs, user_fake_shares = {}, {}
    else:
        user_fake_probs, user_fake_shares = gr.reviewer_fake_probabilities(
            graph_df, probability_column="p_fake"
        )

    if graph_df.empty:
        return {
            "available": False,
            "reason": "no reviews remain after timestamp/user/product validation",
            "groups": [],
        }

    unique_reviewers = int(graph_df["user_id"].nunique())
    if unique_reviewers > MAX_GRAPH_USERS:
        return {
            "available": False,
            "reason": (
                f"unique reviewer count ({unique_reviewers:,}) exceeds limit of "
                f"{MAX_GRAPH_USERS:,}"
            ),
            "groups": [],
        }

    user_embeddings = None
    embedding_status = "not_requested"
    embedding_warning = None
    if use_embeddings:
        try:
            fn = embedding_fn or build_application_user_embeddings
            user_embeddings = dict(fn(graph_df, embedder))
            if not user_embeddings:
                raise PipelineInferenceError("sentence embedder returned no reviewer embeddings")
            embedding_status = "available"
        except Exception as exc:
            user_embeddings = None
            embedding_status = "unavailable"
            embedding_warning = f"sentence embeddings unavailable; behavior-only graph used: {exc}"

    try:
        graph = gr.build_reviewer_graph(
            graph_df,
            user_embeddings=user_embeddings,
            weights=gr.EdgeWeights(),
            edge_threshold=edge_threshold,
            max_users=MAX_GRAPH_USERS,
            max_candidate_pairs=MAX_GRAPH_CANDIDATE_PAIRS,
            max_edges=MAX_GRAPH_EDGES,
        )
    except gr.GraphLimitError as exc:
        return {
            "available": False,
            "reason": str(exc),
            "groups": [],
        }
    communities = gr.detect_communities(graph, seed=seed)
    user_products = graph_df.groupby("user_id")["asin"].apply(set).to_dict()
    clusters = gr.score_clusters(
        graph,
        communities,
        user_products=user_products,
        min_size=min_size,
        max_size=max_size,
        user_fake_probabilities=user_fake_probs,
        user_fake_probability_shares=user_fake_shares,
        nlp_weight=nlp_weight,
    )

    user_review_counts = {
        str(user_id): int(count)
        for user_id, count in graph_df["user_id"].astype(str).value_counts().items()
    }
    groups = []
    for cluster in clusters:
        review_count = sum(
            user_review_counts.get(str(user_id), 0)
            for user_id in cluster.users
        )
        groups.append({
            "cluster_id": int(cluster.cluster_id),
            "reviewers": cluster.users,
            "reviewer_count": len(cluster.users),
            "product_count": int(cluster.products),
            "review_count": int(review_count),
            "suspicion": float(cluster.suspicion),
            "graph_suspicion": float(cluster.graph_suspicion),
            "mean_fake_probability": cluster.mean_fake_probability,
            "fake_probability_share": cluster.fake_probability_share,
            "nlp_contribution": float(cluster.nlp_contribution),
        })

    return {
        "available": True,
        "reason": None,
        "groups": groups,
        "embedding_status": embedding_status,
        "embedding_warning": embedding_warning,
        "graph": {
            "nodes": int(graph.number_of_nodes()),
            "edges": int(graph.number_of_edges()),
            "communities": int(len(communities)),
            "candidate_clusters": int(len(clusters)),
        },
    }


def analyze_application_csv(
    source: str | Path | pd.DataFrame,
    product_id: Any | None = None,
    threshold: float = 0.5,
    model_id: str = MODEL_ID,
    nlp_weight: float = 0.3,
    score_fn: Callable[[list[str], str, int], np.ndarray] | None = None,
    edge_threshold: float = 0.15,
    min_group_size: int = 4,
    max_group_size: int = 30,
    seed: int = 42,
    use_embeddings: bool = False,
    embedder: str = "all-MiniLM-L6-v2",
    embedding_fn: Callable[[pd.DataFrame, str], Mapping[str, np.ndarray]] | None = None,
) -> dict[str, Any]:
    """Process an application CSV and return individual plus group-level results."""
    if not np.isfinite(nlp_weight) or not 0.0 <= nlp_weight <= 1.0:
        raise PipelineValidationError("nlp_weight must be between 0 and 1")

    frame = (
        prepare_application_frame(source)
        if isinstance(source, pd.DataFrame)
        else load_application_csv(source)
    )

    if product_id is not None:
        if "asin" not in frame.columns:
            raise PipelineValidationError(
                "product filtering requires a product ID column "
                "(asin, product_id, or product)"
            )
        selected = str(product_id)
        frame = frame[frame["asin"].fillna("").astype(str) == selected].copy()
        if frame.empty:
            raise PipelineValidationError(f"no reviews found for product ID: {selected}")

    scored = classify_reviews(
        frame,
        threshold=threshold,
        model_id=model_id,
        score_fn=score_fn,
    )
    groups = detect_reviewer_groups(
        scored,
        nlp_weight=nlp_weight,
        edge_threshold=edge_threshold,
        min_size=min_group_size,
        max_size=max_group_size,
        seed=seed,
        use_embeddings=use_embeddings,
        embedder=embedder,
        embedding_fn=embedding_fn,
    )

    fake_count = int(scored["predicted_label"].eq("fake").sum())
    genuine_count = int(scored["predicted_label"].eq("genuine").sum())
    total = int(len(scored))
    prediction_columns = [
        column for column in SAFE_PREDICTION_COLUMNS if column in scored.columns
    ]
    return {
        "product_id": None if product_id is None else str(product_id),
        "summary": {
            "total_reviews": total,
            "predicted_fake_count": fake_count,
            "predicted_genuine_count": genuine_count,
            "fake_review_percentage": 100.0 * fake_count / total if total else 0.0,
        },
        "individual_predictions": scored[prediction_columns].to_dict(orient="records"),
        "group_detection": groups,
        "suspicious_reviewer_groups": groups["groups"],
    }
