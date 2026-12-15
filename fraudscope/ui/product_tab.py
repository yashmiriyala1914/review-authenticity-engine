"""Streamlit interface for application CSV product analysis."""

from __future__ import annotations

from typing import Any

import pandas as pd
import streamlit as st

from ..config import HF_MODEL_REVISION, MODEL_ID
from ..pipeline import (
    PipelineInferenceError,
    PipelineValidationError,
    analyze_application_csv,
    prepare_application_frame,
)
from .model_runtime import get_model_runtime

SUPPORTED_COLUMNS = {
    "Review text": ("text", "review", "review_text", "content"),
    "Reviewer ID": ("user_id", "reviewer_id", "customer_id"),
    "Product ID": ("asin", "product_id", "product"),
    "Timestamp": ("timestamp", "review_date", "date"),
    "Rating": ("rating", "stars", "score"),
}


def available_product_ids(frame: pd.DataFrame) -> list[str]:
    """Return sorted product IDs that can be selected in the UI."""
    if "asin" not in frame.columns:
        return []
    values = frame["asin"].dropna().astype(str).str.strip()
    return sorted({value for value in values if value})


def individual_results_frame(predictions: list[dict[str, Any]]) -> pd.DataFrame:
    """Return only prediction-safe fields for display and download."""
    if not predictions:
        return pd.DataFrame(columns=[
            "text",
            "p_fake",
            "p_genuine",
            "predicted_label",
            "classification_threshold",
            "user_id",
            "asin",
            "timestamp",
            "rating",
        ])

    frame = pd.DataFrame(predictions)
    columns = [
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
    return frame[[column for column in columns if column in frame.columns]].copy()


def group_results_frame(group_detection: dict[str, Any]) -> pd.DataFrame:
    """Flatten suspicious groups for display and CSV download."""
    groups = group_detection.get("groups", []) if isinstance(group_detection, dict) else []
    if not groups:
        return pd.DataFrame(columns=[
            "cluster_id",
            "reviewers",
            "reviewer_count",
            "review_count",
            "product_count",
            "suspicion",
            "graph_suspicion",
            "mean_fake_probability",
            "fake_probability_share",
            "nlp_contribution",
        ])

    frame = pd.DataFrame(groups)
    if "reviewers" in frame.columns:
        frame["reviewers"] = frame["reviewers"].apply(
            lambda values: "; ".join(str(value) for value in values)
            if isinstance(values, list)
            else str(values)
        )
    if "product_count" in frame.columns:
        frame = frame.rename(columns={"product_count": "shared_product_count"})
    return frame


def render() -> None:
    st.subheader("Analyze a product CSV", anchor=False)
    st.caption(
        "Upload authorized review data for individual NLP predictions and coordinated graph analysis."
    )

    uploaded = st.file_uploader(
        "Upload review CSV",
        type=["csv"],
        help="The CSV must contain review text; reviewer, product, and timestamp columns enable graph analysis.",
    )
    if uploaded is None:
        st.info("Upload a CSV to begin product analysis.")
        return

    upload_key = f"{uploaded.name}:{getattr(uploaded, 'size', '')}"
    if st.session_state.get("product_upload_key") != upload_key:
        st.session_state["product_upload_key"] = upload_key
        st.session_state.pop("product_analysis_result", None)

    try:
        raw = pd.read_csv(uploaded)
    except pd.errors.EmptyDataError:
        st.error("The uploaded CSV is empty.")
        return
    except Exception as exc:
        st.error(f"Could not read the uploaded CSV: {exc}")
        return

    try:
        prepared = prepare_application_frame(raw)
    except PipelineValidationError as exc:
        st.error(str(exc))
        return

    with st.expander("Supported columns and aliases", expanded=False):
        for name, aliases in SUPPORTED_COLUMNS.items():
            st.markdown(f"**{name}:** {', '.join(aliases)}")
        st.caption("Column names are case-insensitive and accept spaces or hyphens.")

    st.markdown("#### Uploaded review preview")
    st.dataframe(prepared.head(20), use_container_width=True, height=280)

    product_ids = available_product_ids(prepared)
    options = ["All products", *product_ids]
    selected_label = st.selectbox(
        "Product",
        options,
        help="Analyze every product or restrict inference and graph analysis to one product.",
    )
    selected_product = None if selected_label == "All products" else selected_label

    if selected_product is not None:
        st.caption(f"Selected product: `{selected_product}`")
    elif product_ids:
        st.caption(f"Analyzing {len(product_ids)} detected product ID(s).")
    else:
        st.caption("No product ID column was detected; individual review analysis can still run.")

    st.markdown("#### Analysis configuration")
    threshold = st.slider(
        "Fake probability threshold",
        min_value=0.0,
        max_value=1.0,
        value=0.5,
        step=0.01,
    )
    nlp_weight = st.slider(
        "NLP contribution to group ranking",
        min_value=0.0,
        max_value=1.0,
        value=0.3,
        step=0.05,
        help="Adds reviewer mean fake probability to the graph suspicion score.",
    )
    use_embeddings = st.checkbox(
        "Use optional reviewer text embeddings",
        value=False,
        help="Uses all-MiniLM-L6-v2 when available; graph analysis falls back to behavior only on failure.",
    )

    if st.button("Run product analysis", type="primary"):
        with st.spinner("Scoring individual reviews and detecting reviewer groups"):
            try:
                runtime = get_model_runtime(MODEL_ID, HF_MODEL_REVISION)

                def runtime_score_fn(texts, model_id, batch_size):
                    del model_id
                    del batch_size
                    return runtime.score_fake_probabilities(texts)

                result = analyze_application_csv(
                    source=prepared,
                    product_id=selected_product,
                    threshold=float(threshold),
                    model_id=MODEL_ID,
                    nlp_weight=float(nlp_weight),
                    use_embeddings=use_embeddings,
                    embedder="all-MiniLM-L6-v2",
                    score_fn=runtime_score_fn,
                )
                st.session_state["product_analysis_result"] = result
            except (PipelineValidationError, PipelineInferenceError) as exc:
                st.session_state.pop("product_analysis_result", None)
                st.error(str(exc))
            except Exception as exc:
                st.session_state.pop("product_analysis_result", None)
                st.error(f"Analysis could not be completed: {exc}")

    result = st.session_state.get("product_analysis_result")
    if not isinstance(result, dict):
        return

    st.divider()
    st.markdown("### Individual review results")
    summary = result["summary"]
    metric_columns = st.columns(4)
    metric_columns[0].metric("Total reviews", f"{summary['total_reviews']:,}")
    metric_columns[1].metric("Fake reviews", f"{summary['predicted_fake_count']:,}")
    metric_columns[2].metric("Genuine reviews", f"{summary['predicted_genuine_count']:,}")
    metric_columns[3].metric(
        "Fake-review percentage",
        f"{summary['fake_review_percentage']:.1f}%",
    )

    individual = individual_results_frame(result["individual_predictions"])
    search = st.text_input(
        "Search individual predictions",
        placeholder="Search review text, reviewer ID, or product ID",
    )
    if search:
        searchable = [
            column
            for column in ("text", "user_id", "asin", "predicted_label")
            if column in individual.columns
        ]
        if searchable:
            mask = pd.Series(False, index=individual.index)
            query = search.casefold()
            for column in searchable:
                mask |= individual[column].fillna("").astype(str).str.casefold().str.contains(query)
            individual = individual[mask]

    if individual.empty:
        st.info("No individual predictions match the current search.")
    else:
        st.dataframe(
            individual,
            use_container_width=True,
            hide_index=True,
            column_config={
                "p_fake": st.column_config.ProgressColumn(
                    "Fake probability",
                    format="percent",
                    min_value=0.0,
                    max_value=1.0,
                ),
                "p_genuine": st.column_config.ProgressColumn(
                    "Genuine probability",
                    format="percent",
                    min_value=0.0,
                    max_value=1.0,
                ),
            },
        )

    st.download_button(
        "Download individual predictions CSV",
        data=individual.to_csv(index=False).encode("utf-8"),
        file_name="individual_review_predictions.csv",
        mime="text/csv",
        disabled=individual.empty,
    )

    st.divider()
    st.markdown("### Coordinated reviewer groups")
    group_detection = result["group_detection"]
    if not group_detection["available"]:
        st.warning(
            "Group detection unavailable: "
            + str(group_detection.get("reason", "required graph metadata is missing"))
        )
    else:
        graph = group_detection["graph"]
        st.success(
            f"{len(group_detection['groups'])} suspicious group(s) identified "
            "(not confirmed fraud)."
        )

        graph_metrics = st.columns(4)
        graph_metrics[0].metric("Graph nodes", f"{graph['nodes']:,}")
        graph_metrics[1].metric("Graph edges", f"{graph['edges']:,}")
        graph_metrics[2].metric("Communities", f"{graph['communities']:,}")
        graph_metrics[3].metric("Candidate groups", f"{graph['candidate_clusters']:,}")

        embedding_status = group_detection.get("embedding_status", "not_requested")
        if embedding_status == "available":
            st.info("Reviewer text embeddings contributed to graph edge weights.")
        elif embedding_status == "unavailable":
            st.warning(group_detection.get("embedding_warning", "Using behavior-only graph analysis."))
        else:
            st.caption("Behavior-only graph analysis was used; embeddings were not requested.")

        groups = group_results_frame(group_detection)
        if groups.empty:
            st.info("No sufficiently sized coordinated groups were found.")
        else:
            st.dataframe(
                groups,
                use_container_width=True,
                hide_index=True,
                column_config={
                    "mean_fake_probability": st.column_config.ProgressColumn(
                        "Mean fake probability",
                        format="percent",
                        min_value=0.0,
                        max_value=1.0,
                    ),
                    "fake_probability_share": st.column_config.ProgressColumn(
                        "Flagged-review share",
                        format="percent",
                        min_value=0.0,
                        max_value=1.0,
                    ),
                    "suspicion": st.column_config.NumberColumn(format="%.4f"),
                    "graph_suspicion": st.column_config.NumberColumn(format="%.4f"),
                    "nlp_contribution": st.column_config.NumberColumn(format="%.4f"),
                },
            )

            for group in group_detection["groups"]:
                with st.expander(
                    f"Group {group['cluster_id']} — "
                    f"{group['reviewer_count']} reviewers, "
                    f"{group['product_count']} shared products"
                ):
                    st.write(
                        "Reviewers: "
                        + ", ".join(str(reviewer) for reviewer in group["reviewers"])
                    )
                    st.caption(
                        "Suspicious means statistically unusual reviewer coordination. "
                        "It does not confirm fraud."
                    )

            st.download_button(
                "Download suspicious reviewer groups CSV",
                data=groups.to_csv(index=False).encode("utf-8"),
                file_name="suspicious_reviewer_groups.csv",
                mime="text/csv",
                disabled=groups.empty,
            )
