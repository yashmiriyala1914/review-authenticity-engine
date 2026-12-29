"""Tab 2: browse the reviewer clusters found by the graph analysis."""

from __future__ import annotations

import html

import altair as alt
import networkx as nx
import pandas as pd
import streamlit as st

from .. import rings as rg
from .html_parts import legend, pluralize, stat_tiles
from .palette import ACCENT, BAND_COLORS, GRID, NEUTRAL, TIER_COLORS, VERDICT_COLORS, band_scale, tier_scale

LIVE_SOURCE = "Live Analysis"
BENCHMARK_SOURCE = "Research Benchmark"

FILTER_DEFAULTS = {
    "ring_query": "",
    "ring_min_share": 0,
    "ring_sort": next(iter(rg.SORT_OPTIONS)),
    "ring_hide_artifacts": False,
}


@st.cache_data(show_spinner=False)
def _load() -> list[dict]:
    return rg.load_rings()


def _reset_filters() -> None:
    for key, value in FILTER_DEFAULTS.items():
        st.session_state[key] = value


def _on_table_select() -> None:
    rows = st.session_state["ring_table"].selection.rows
    ids = st.session_state.get("ring_visible_ids", [])
    if rows and rows[0] < len(ids):
        st.session_state["selected_cluster"] = ids[rows[0]]


def _on_scatter_select() -> None:
    picked = st.session_state["ring_scatter"].selection.get("pick", [])
    if picked:
        st.session_state["selected_cluster"] = picked[0]["Cluster"]


def _overview_scatter(table: pd.DataFrame, selected) -> alt.Chart:
    pick = alt.selection_point(name="pick", fields=["Cluster"], on="click")
    data = table.assign(Selected=table["Cluster"] == selected)
    return alt.Chart(data).mark_circle().encode(
        x=alt.X("Reviewers:Q", title="Reviewers in cluster", scale=alt.Scale(zero=False, padding=8)),
        y=alt.Y("Planted share:Q", title="Planted-fake share", axis=alt.Axis(format="%"),
                scale=alt.Scale(domain=[min(0.45, float(table["Planted share"].min()) - 0.05), 1.0])),
        size=alt.Size("Products:Q", scale=alt.Scale(range=[40, 420]), legend=alt.Legend(title="Products", orient="right")),
        color=alt.Color("Band:N", scale=band_scale(), legend=alt.Legend(title="Band", orient="right")),
        opacity=alt.condition("datum.Selected", alt.value(1.0), alt.value(0.6)),
        stroke=alt.condition("datum.Selected", alt.value("#1d1d1f"), alt.value("white")),
        strokeWidth=alt.condition("datum.Selected", alt.value(2.5), alt.value(0.8)),
        tooltip=["Cluster", "Reviewers", "Products", alt.Tooltip("Planted share:Q", format=".0%"), "Band"],
    ).add_params(pick).properties(height=300).configure_axis(gridColor=GRID).configure_view(strokeWidth=0)


def _label_mix(rings: list[dict]) -> alt.Chart:
    counts = pd.Series([rg.tier_name(r.get("tier")) for ring in rings for r in ring.get("reviews", [])]).value_counts()
    frame = pd.DataFrame({"Label": counts.index, "Reviews": counts.to_numpy()})
    frame["Share"] = frame["Reviews"] / frame["Reviews"].sum()
    order = [k for k in TIER_COLORS if k != "Product"]
    frame["rank"] = frame["Label"].map({k: i for i, k in enumerate(order)})
    return (
        alt.Chart(frame)
        .mark_bar(height=22)
        .encode(
            x=alt.X("sum(Reviews):Q", stack="normalize", axis=alt.Axis(format="%", title=None, tickCount=5)),
            color=alt.Color("Label:N", scale=tier_scale(), legend=None),
            order=alt.Order("rank:Q", sort="ascending"),
            tooltip=["Label", "Reviews", alt.Tooltip("Share:Q", format=".0%")],
        )
        .properties(height=48)
        .configure_view(strokeWidth=0)
    )


def _network_chart(reviews: list[dict]) -> alt.LayerChart:
    g = nx.Graph()
    for r in reviews:
        user, product = f"u:{r.get('user_id')}", f"p:{r.get('asin')}"
        g.add_node(user, kind="Reviewer", label=rg.tier_name(r.get("tier")), name=r.get("user_id"))
        g.add_node(product, kind="Product", label="Product", name=r.get("asin"))
        g.add_edge(user, product, label=rg.tier_name(r.get("tier")))
    pos = nx.spring_layout(g, seed=7, k=0.9 / max(1, len(g) ** 0.5))
    degree = dict(g.degree())

    nodes = pd.DataFrame([{"x": pos[n][0], "y": pos[n][1], "links": degree[n], **g.nodes[n]} for n in g.nodes])
    edges = pd.DataFrame(
        [{"x": pos[a][0], "y": pos[a][1], "x2": pos[b][0], "y2": pos[b][1], "label": d["label"]}
         for a, b, d in g.edges(data=True)]
    )
    axis = alt.Axis(title=None, labels=False, ticks=False, domain=False, grid=False)
    hover = alt.selection_point(name="hover", fields=["label"], on="pointerover", clear="pointerout", empty=True)
    edge_layer = alt.Chart(edges).mark_rule(strokeWidth=1).encode(
        x=alt.X("x:Q", axis=axis), y=alt.Y("y:Q", axis=axis), x2="x2:Q", y2="y2:Q",
        color=alt.Color("label:N", scale=tier_scale(), legend=None),
        opacity=alt.condition(hover, alt.value(0.45), alt.value(0.08)),
    )
    node_layer = alt.Chart(nodes).mark_point(filled=True, stroke="white", strokeWidth=1).encode(
        x="x:Q",
        y="y:Q",
        shape=alt.Shape("kind:N", scale=alt.Scale(domain=["Reviewer", "Product"], range=["circle", "square"]),
                        legend=None),
        size=alt.condition("datum.kind == 'Product'", alt.value(220), alt.value(120)),
        color=alt.Color("label:N", scale=tier_scale(), legend=None),
        opacity=alt.condition(hover, alt.value(1.0), alt.value(0.25)),
        tooltip=[alt.Tooltip("kind:N", title="Type"), alt.Tooltip("name:N", title="ID"),
                 alt.Tooltip("label:N", title="Label"), alt.Tooltip("links:Q", title="Links")],
    ).add_params(hover)
    return (edge_layer + node_layer).properties(height=360).configure_view(strokeWidth=0).interactive()


def _style_labels(frame: pd.DataFrame):
    def color(value: str) -> str:
        c = TIER_COLORS.get(value)
        return f"color: {c}; font-weight: 500" if c else ""

    return frame.style.map(color, subset=["Label"])


def _ring_detail(ring: dict, hide_artifacts: bool) -> None:
    summary = rg.summarize_ring(ring)
    reviews = ring.get("reviews", [])
    shown = [r for r in reviews if not (hide_artifacts and rg.is_low_quality_review(r.get("text", "")))]
    band_color = BAND_COLORS.get(summary["risk"], NEUTRAL)

    st.subheader(f"Cluster {summary['cluster_id']}", anchor=False)
    st.markdown(
        stat_tiles([
            {"label": "Planted share", "value": f"{summary['fake_ratio']:.0%}", "note": f"{summary['risk']} band",
             "color": band_color},
            {"label": "Reviewers", "value": summary["size"], "color": ACCENT},
            {"label": "Products", "value": summary["products"], "color": TIER_COLORS["Product"]},
            {"label": "Degenerate text", "value": summary["artifacts"], "note": "word loops, fragments",
             "color": TIER_COLORS["Planted: paraphrased"]},
        ]),
        unsafe_allow_html=True,
    )

    graph_col, table_col = st.columns([1, 1.25], gap="large")
    with graph_col:
        st.markdown(legend({k: v for k, v in TIER_COLORS.items()}), unsafe_allow_html=True)
        st.altair_chart(_network_chart(reviews), use_container_width=True)
        st.markdown(
            '<p class="note">Circles are reviewers, squares are products. Hover a node to isolate its label; '
            "scroll to zoom, drag to pan.</p>",
            unsafe_allow_html=True,
        )
    with table_col:
        st.caption(
            f"{len(shown)} of {len(reviews)} exported reviews"
            + (" (degenerate generated text hidden)" if hide_artifacts and len(shown) < len(reviews) else "")
        )
        table = pd.DataFrame(
            [
                {
                    "Label": rg.tier_name(r.get("tier")),
                    "Text": html.unescape(str(r.get("text", ""))).strip(),
                    "Rating": r.get("rating"),
                    "Fake probability": r.get("p_fake"),
                    "Reviewer": r.get("user_id"),
                    "Product": r.get("asin"),
                }
                for r in shown
            ]
        )
        if table.empty:
            st.info("Every review in this cluster is hidden by the degenerate-text filter.")
            return
        st.dataframe(
            _style_labels(table),
            hide_index=True,
            width="stretch",
            height=430,
            column_config={
                "Label": st.column_config.TextColumn(width="medium"),
                "Text": st.column_config.TextColumn(width="large"),
                "Rating": st.column_config.NumberColumn(format="%.0f", width="small"),
                "Fake probability": st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=1.0),
            },
        )


def build_live_cluster_reviews(group: dict, individual_predictions: list[dict]) -> list[dict]:
    """Return individual review predictions authored by reviewers in the given cluster."""
    reviewers = group.get("reviewers", []) if isinstance(group, dict) else []
    member_ids = {str(user_id) for user_id in reviewers if user_id is not None}
    if not member_ids or not individual_predictions:
        return []
    return [
        review
        for review in individual_predictions
        if review.get("user_id") is not None and str(review.get("user_id")) in member_ids
    ]


def build_live_groups_table(groups: list[dict]) -> pd.DataFrame:
    """Build the overview table for live reviewer clusters."""
    columns = [
        "Cluster ID",
        "Reviewer count",
        "Review count",
        "Shared products",
        "Suspicion score",
        "Graph suspicion",
        "Mean fake probability",
        "Flagged-review share",
        "NLP contribution",
    ]
    if not groups:
        return pd.DataFrame(columns=columns)
    rows = [
        {
            "Cluster ID": group.get("cluster_id"),
            "Reviewer count": int(group.get("reviewer_count", len(group.get("reviewers", [])))),
            "Review count": int(group.get("review_count", 0)),
            "Shared products": int(group.get("product_count", 0)),
            "Suspicion score": float(group.get("suspicion", 0.0)),
            "Graph suspicion": float(group.get("graph_suspicion", 0.0)),
            "Mean fake probability": group.get("mean_fake_probability"),
            "Flagged-review share": group.get("fake_probability_share"),
            "NLP contribution": float(group.get("nlp_contribution", 0.0)),
        }
        for group in groups
    ]
    return pd.DataFrame(rows, columns=columns)


def build_live_reviews_table(reviews: list[dict]) -> pd.DataFrame:
    """Build the detail review table for a live reviewer cluster."""
    columns = ["Predicted label", "Fake probability", "Review text", "Rating", "Reviewer ID", "Product ID", "Timestamp"]
    if not reviews:
        return pd.DataFrame(columns=columns)
    rows = [
        {
            "Predicted label": str(review.get("predicted_label", "unknown")),
            "Fake probability": review.get("p_fake"),
            "Review text": html.unescape(str(review.get("text", ""))).strip(),
            "Rating": review.get("rating"),
            "Reviewer ID": review.get("user_id"),
            "Product ID": review.get("asin"),
            "Timestamp": review.get("timestamp"),
        }
        for review in reviews
    ]
    return pd.DataFrame(rows, columns=columns)


def _live_overview_scatter(table: pd.DataFrame, selected) -> alt.Chart:
    pick = alt.selection_point(name="live_pick", fields=["Cluster ID"], on="click")
    data = table.assign(Selected=table["Cluster ID"] == selected)
    return (
        alt.Chart(data)
        .mark_circle()
        .encode(
            x=alt.X("Reviewer count:Q", title="Reviewers in cluster", scale=alt.Scale(zero=False, padding=4)),
            y=alt.Y("Suspicion score:Q", title="Suspicion score", scale=alt.Scale(zero=True)),
            size=alt.Size("Shared products:Q", scale=alt.Scale(range=[60, 420]),
                          legend=alt.Legend(title="Shared products", orient="right")),
            color=alt.Color("Mean fake probability:Q", title="Mean fake probability",
                            scale=alt.Scale(domain=[0, 1], scheme="orangered")),
            opacity=alt.condition("datum.Selected", alt.value(1.0), alt.value(0.65)),
            stroke=alt.condition("datum.Selected", alt.value("#1d1d1f"), alt.value("white")),
            strokeWidth=alt.condition("datum.Selected", alt.value(2.5), alt.value(0.8)),
            tooltip=[
                "Cluster ID",
                "Reviewer count",
                "Review count",
                "Shared products",
                alt.Tooltip("Suspicion score:Q", format=".4f"),
                alt.Tooltip("Mean fake probability:Q", format=".1%"),
            ],
        )
        .add_params(pick)
        .properties(height=300)
        .configure_axis(gridColor=GRID)
        .configure_view(strokeWidth=0)
    )


def _live_network_chart(reviews: list[dict]) -> alt.LayerChart | None:
    valid = [r for r in reviews if r.get("user_id") is not None and r.get("asin") is not None]
    if not valid:
        return None
    g = nx.Graph()
    for r in valid:
        label = str(r.get("predicted_label", "unknown"))
        user, product = f"u:{r.get('user_id')}", f"p:{r.get('asin')}"
        g.add_node(user, kind="Reviewer", label=label, name=str(r.get("user_id")))
        g.add_node(product, kind="Product", label="product", name=str(r.get("asin")))
        g.add_edge(user, product, label=label)
    pos = nx.spring_layout(g, seed=7, k=0.9 / max(1, len(g) ** 0.5))
    degree = dict(g.degree())

    nodes = pd.DataFrame([{"x": pos[n][0], "y": pos[n][1], "links": degree[n], **g.nodes[n]} for n in g.nodes])
    edges = pd.DataFrame(
        [{"x": pos[a][0], "y": pos[a][1], "x2": pos[b][0], "y2": pos[b][1], "label": d["label"]}
         for a, b, d in g.edges(data=True)]
    )
    axis = alt.Axis(title=None, labels=False, ticks=False, domain=False, grid=False)
    live_scale = alt.Scale(
        domain=["fake", "genuine", "product", "unknown"],
        range=[VERDICT_COLORS["fake"], VERDICT_COLORS["genuine"], TIER_COLORS["Product"], NEUTRAL],
    )
    edge_layer = alt.Chart(edges).mark_rule(strokeWidth=1).encode(
        x=alt.X("x:Q", axis=axis), y=alt.Y("y:Q", axis=axis), x2="x2:Q", y2="y2:Q",
        color=alt.Color("label:N", scale=live_scale, legend=None),
        opacity=alt.value(0.35),
    )
    node_layer = alt.Chart(nodes).mark_point(filled=True, stroke="white", strokeWidth=1).encode(
        x="x:Q",
        y="y:Q",
        shape=alt.Shape("kind:N", scale=alt.Scale(domain=["Reviewer", "Product"], range=["circle", "square"]),
                        legend=None),
        size=alt.condition("datum.kind == 'Product'", alt.value(220), alt.value(120)),
        color=alt.Color("label:N", scale=live_scale, legend=None),
        tooltip=[alt.Tooltip("kind:N", title="Type"), alt.Tooltip("name:N", title="ID"),
                 alt.Tooltip("label:N", title="Prediction"), alt.Tooltip("links:Q", title="Links")],
    )
    return (edge_layer + node_layer).properties(height=340).configure_view(strokeWidth=0).interactive()


def _on_live_table_select() -> None:
    rows = st.session_state["live_ring_table"].selection.rows
    ids = st.session_state.get("live_ring_visible_ids", [])
    if rows and rows[0] < len(ids):
        st.session_state["live_selected_cluster"] = ids[rows[0]]


def _on_live_scatter_select() -> None:
    picked = st.session_state["live_ring_scatter"].selection.get("live_pick", [])
    if picked:
        st.session_state["live_selected_cluster"] = picked[0]["Cluster ID"]


def _render_live(result: dict | None) -> None:
    if not isinstance(result, dict):
        st.info(
            "No live analysis results yet. Upload and run a CSV in the "
            "Product analysis tab to inspect detected reviewer clusters here."
        )
        return

    summary = result.get("summary") or {}
    product_id = result.get("product_id")
    scope = f"Product `{product_id}`" if product_id is not None else "All products"
    group_detection = result.get("group_detection")
    if not isinstance(group_detection, dict) or not group_detection.get("available"):
        reason = (
            group_detection.get("reason", "required graph metadata is missing")
            if isinstance(group_detection, dict)
            else "group detection results are missing"
        )
        st.warning(f"Group detection unavailable for the current live analysis: {reason}")
        st.markdown(
            stat_tiles([
                {"label": "Total reviews", "value": f"{int(summary.get('total_reviews', 0)):,}", "color": ACCENT},
                {"label": "Predicted fake", "value": f"{int(summary.get('predicted_fake_count', 0)):,}",
                 "color": VERDICT_COLORS["fake"]},
                {"label": "Fake share", "value": f"{float(summary.get('fake_review_percentage', 0.0)):.1f}%",
                 "color": TIER_COLORS["Planted: template"]},
            ]),
            unsafe_allow_html=True,
        )
        st.caption(f"Analyzed scope: {scope}.")
        return

    groups = group_detection.get("groups") or []
    graph = group_detection.get("graph") or {}
    embedding_status = group_detection.get("embedding_status", "not_requested")
    st.markdown(
        '<p class="note"><strong>Data source: Live Analysis (uploaded CSV from Product analysis).</strong> '
        "Clusters represent suspicious coordination patterns, not confirmed fraud. "
        "Graph suspicion measures behavioral relationships in the graph pipeline (review timing proximity, "
        "shared-product Jaccard overlap, and optional MiniLM text-embedding edge similarity). "
        "Individual fake-review probability and graph suspicion are separate measurements, so reviews "
        "predicted as genuine can still appear inside a suspicious cluster.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        stat_tiles([
            {"label": "Detected clusters", "value": f"{len(groups):,}", "color": ACCENT},
            {"label": "Graph nodes", "value": f"{int(graph.get('nodes', 0)):,}", "color": TIER_COLORS["Product"]},
            {"label": "Graph edges", "value": f"{int(graph.get('edges', 0)):,}",
             "color": TIER_COLORS["Planted: combinatorial"]},
            {"label": "Fake review share", "value": f"{float(summary.get('fake_review_percentage', 0.0)):.1f}%",
             "color": VERDICT_COLORS["fake"]},
        ]),
        unsafe_allow_html=True,
    )
    st.caption(
        f"Scope: {scope} · Reviews analyzed: {int(summary.get('total_reviews', 0)):,} · "
        f"Embeddings: {embedding_status}"
    )

    if not groups:
        st.info("No coordinated reviewer groups met the cluster size thresholds for this upload.")
        return

    table = build_live_groups_table(groups)
    ids = [g.get("cluster_id") for g in groups]
    st.session_state["live_ring_visible_ids"] = ids
    if st.session_state.get("live_selected_cluster") not in ids:
        st.session_state["live_selected_cluster"] = ids[0]
    selected_id = st.session_state["live_selected_cluster"]

    chart_col, table_col = st.columns([1.1, 1], gap="large")
    with chart_col:
        st.caption(f"{pluralize(len(groups), 'cluster')}. Click a point or a row to inspect it.")
        st.altair_chart(
            _live_overview_scatter(table, selected_id),
            use_container_width=True,
            on_select=_on_live_scatter_select,
            key="live_ring_scatter",
        )
    with table_col:
        st.caption("Detected clusters")
        st.dataframe(
            table[["Cluster ID", "Suspicion score", "Mean fake probability", "Reviewer count", "Review count"]],
            hide_index=True,
            width="stretch",
            height=320,
            on_select=_on_live_table_select,
            selection_mode="single-row",
            key="live_ring_table",
            column_config={
                "Suspicion score": st.column_config.NumberColumn(format="%.4f"),
                "Mean fake probability": st.column_config.ProgressColumn(
                    format="percent", min_value=0.0, max_value=1.0
                ),
            },
        )

    selected_group = next(g for g in groups if g.get("cluster_id") == selected_id)
    predictions = result.get("individual_predictions") or []
    cluster_reviews = build_live_cluster_reviews(selected_group, predictions)

    st.divider()
    st.subheader(f"Live Cluster {selected_group.get('cluster_id')}", anchor=False)
    mean_fake = selected_group.get("mean_fake_probability")
    mean_fake_str = "n/a" if mean_fake is None else f"{float(mean_fake):.1%}"
    st.markdown(
        stat_tiles([
            {"label": "Suspicion score", "value": f"{float(selected_group.get('suspicion', 0.0)):.4f}",
             "color": VERDICT_COLORS["fake"]},
            {"label": "Graph suspicion", "value": f"{float(selected_group.get('graph_suspicion', 0.0)):.4f}",
             "color": ACCENT},
            {"label": "Mean fake prob", "value": mean_fake_str, "color": TIER_COLORS["Planted: template"]},
            {"label": "Reviewers / Reviews",
             "value": f"{int(selected_group.get('reviewer_count', 0))} / {int(selected_group.get('review_count', 0))}",
             "color": TIER_COLORS["Product"]},
        ]),
        unsafe_allow_html=True,
    )
    st.write("Reviewers: " + ", ".join(str(r) for r in selected_group.get("reviewers", [])))

    graph_col, table_col = st.columns([1, 1.25], gap="large")
    with graph_col:
        net_chart = _live_network_chart(cluster_reviews)
        if net_chart is None:
            st.info("No reviewer–product graph metadata available for this cluster.")
        else:
            st.markdown(
                legend({
                    "Predicted fake": VERDICT_COLORS["fake"],
                    "Predicted genuine": VERDICT_COLORS["genuine"],
                    "Product": TIER_COLORS["Product"],
                }),
                unsafe_allow_html=True,
            )
            st.altair_chart(net_chart, use_container_width=True)
            st.caption(
                "Circles are reviewers, squares are products. Suspicious means statistically unusual "
                "coordination; it does not confirm fraud."
            )
    with table_col:
        reviews_table = build_live_reviews_table(cluster_reviews)
        st.caption(f"{pluralize(len(reviews_table), 'review')} linked to cluster reviewers")
        if reviews_table.empty:
            st.info("No individual review predictions match the reviewers in this cluster.")
        else:
            st.dataframe(
                reviews_table,
                hide_index=True,
                width="stretch",
                height=380,
                column_config={
                    "Fake probability": st.column_config.ProgressColumn(
                        format="percent", min_value=0.0, max_value=1.0
                    ),
                    "Review text": st.column_config.TextColumn(width="large"),
                    "Rating": st.column_config.NumberColumn(format="%.0f", width="small"),
                },
            )


def _render_benchmark() -> None:
    rings = _load()
    if not rings:
        st.info("detected_rings.json is missing or empty. Run scripts/build_graph.py to produce it.")
        return

    st.markdown(
        '<p class="note"><strong>Data source: Research Benchmark (static synthetic export, '
        "detected_rings.json).</strong> "
        "Reviewer clusters from one offline run of the graph analysis on the synthetic dataset. "
        "Reviewers are linked when they review the same product close together in time, write similar text, "
        "or share products; Louvain community detection then groups them. The planted-fake share uses "
        "ground-truth labels and is shown to evaluate the clustering, not as a model output.</p>",
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="finding"><strong>Selection caveat.</strong> This export comes from the original notebook, '
        "which kept only clusters where more than half the members were planted, so every cluster here is above "
        "50% by construction and the shares overstate precision. scripts/build_graph.py now ranks clusters "
        "without labels; re-running it on the full data will replace this file.</div>",
        unsafe_allow_html=True,
    )

    stats = rg.overview(rings)
    st.markdown(
        stat_tiles([
            {"label": "Clusters", "value": f"{stats['rings']:,}", "color": ACCENT},
            {"label": "Reviews in clusters", "value": f"{stats['reviews']:,}", "color": TIER_COLORS["Product"]},
            {"label": "Median planted share", "value": f"{stats['median_fake_ratio']:.0%}",
             "color": TIER_COLORS["Planted: template"]},
            {"label": "Critical clusters", "value": f"{stats['critical']:,}", "note": "80% planted or more",
             "color": BAND_COLORS["Critical"]},
        ]),
        unsafe_allow_html=True,
    )
    st.caption("Reviews in clusters by label")
    st.markdown(legend({k: v for k, v in TIER_COLORS.items() if k != "Product"}), unsafe_allow_html=True)
    st.altair_chart(_label_mix(rings), use_container_width=True)

    for key, value in FILTER_DEFAULTS.items():
        st.session_state.setdefault(key, value)

    f1, f2, f3, f4 = st.columns([2.2, 1.6, 1.8, 0.8], vertical_alignment="bottom")
    f1.text_input("Search", key="ring_query", placeholder="Cluster, reviewer or product ID")
    f2.slider("Minimum planted share", 0, 100, step=5, format="%d%%", key="ring_min_share")
    f3.selectbox("Sort by", list(rg.SORT_OPTIONS), key="ring_sort")
    f4.button("Reset", on_click=_reset_filters, width="stretch")
    hide = st.toggle("Hide degenerate generated text", key="ring_hide_artifacts",
                     help="Repeated words or very low word variety, mostly from the broken paraphrasing step")

    filtered = rg.filter_and_sort(
        rings,
        query=st.session_state["ring_query"],
        min_fake_ratio=st.session_state["ring_min_share"] / 100,
        sort=st.session_state["ring_sort"],
    )
    if not filtered:
        st.info("No clusters match these filters.")
        return

    ids = [r.get("cluster_id") for r in filtered]
    st.session_state["ring_visible_ids"] = ids
    if st.session_state.get("selected_cluster") not in ids:
        st.session_state["selected_cluster"] = ids[0]
    selected_id = st.session_state["selected_cluster"]

    table = pd.DataFrame([rg.summarize_ring(r) for r in filtered]).rename(
        columns={
            "cluster_id": "Cluster", "size": "Reviewers", "reviews": "Reviews", "products": "Products",
            "fake_ratio": "Planted share", "risk": "Band", "artifacts": "Degenerate text",
        }
    )

    chart_col, table_col = st.columns([1.1, 1], gap="large")
    with chart_col:
        st.caption(f"{len(filtered)} of {len(rings)} clusters. Click a point or a row to inspect it.")
        st.altair_chart(_overview_scatter(table, selected_id), use_container_width=True,
                        on_select=_on_scatter_select, key="ring_scatter")
    with table_col:
        st.caption("Clusters")
        st.dataframe(
            table[["Cluster", "Planted share", "Reviewers", "Band"]],
            hide_index=True,
            width="stretch",
            height=330,
            on_select=_on_table_select,
            selection_mode="single-row",
            key="ring_table",
            column_config={
                "Planted share": st.column_config.ProgressColumn(format="percent", min_value=0.0, max_value=1.0),
            },
        )

    st.divider()
    _ring_detail(next(r for r in filtered if r.get("cluster_id") == selected_id), hide)


def render() -> None:
    live_result = st.session_state.get("product_analysis_result")
    has_live = isinstance(live_result, dict)
    source = st.radio(
        "Data source",
        [LIVE_SOURCE, BENCHMARK_SOURCE],
        index=0 if has_live else 1,
        horizontal=True,
        help="Switch between the latest uploaded CSV analysis and the precomputed synthetic research benchmark.",
    )
    if source == LIVE_SOURCE:
        _render_live(live_result)
    else:
        _render_benchmark()
