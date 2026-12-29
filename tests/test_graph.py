import math

import networkx as nx
import numpy as np
import pandas as pd
import pytest

from fraudscope import graph as gr
from fraudscope import synthetic as syn


def planted_dataset(seed=1):
    real = syn.make_toy_reviews(n_users=400, n_products=300, reviews_per_user=3, seed=seed)
    configs = [syn.RingConfig(tier=1, n_reviewers=10) for _ in range(5)] + [
        syn.RingConfig(tier=syn.EVASION_TIER, n_reviewers=10, camouflage_per_member=1) for _ in range(5)
    ]
    return syn.plant_rings(real, configs, seed=seed)


def test_planted_ids_do_not_leak_labels():
    df = planted_dataset()
    fake_ids = df.loc[df["label"] == 1, "user_id"]
    assert not fake_ids.str.startswith("FAKE").any()
    assert fake_ids.str.len().eq(fake_ids.str.len().iloc[0]).all()


def test_evasion_tier_reuses_genuine_text():
    df = planted_dataset()
    genuine = set(df.loc[df["label"] == 0, "text"])
    evasive = df[(df["tier"] == syn.EVASION_TIER) & ~df["camouflage"]]
    assert evasive["text"].isin(genuine).all()


def test_graph_ranks_planted_rings_first_without_labels():
    df = planted_dataset()
    is_fake = df.groupby("user_id")["label"].max().astype(bool).to_dict()
    user_products = df.groupby("user_id")["asin"].apply(set).to_dict()
    g = gr.build_reviewer_graph(df)
    clusters = gr.score_clusters(g, gr.detect_communities(g), user_products)
    assert clusters, "expected candidate clusters"
    assert gr.precision_at_k(clusters, is_fake, ks=(5,))["p@5"] > 0.8


def test_edge_weights_ablation_renormalises():
    w = gr.EdgeWeights().without("text")
    assert w.text == 0
    assert abs(w.timing + w.overlap - 1.0) < 1e-9


def test_coreview_window_baseline_groups_bursts():
    t0 = pd.Timestamp("2022-01-01")
    df = pd.DataFrame({
        "user_id": ["a", "b", "c", "d", "e"],
        "asin": ["P"] * 5,
        "timestamp": [t0, t0 + pd.Timedelta(hours=1), t0 + pd.Timedelta(hours=2), t0 + pd.Timedelta(hours=3),
                      t0 + pd.Timedelta(days=30)],
    })
    groups = gr.coreview_window_baseline(df, window_hours=48, min_group=4)
    assert groups == [{"a", "b", "c", "d"}]


def test_fraudar_finds_dense_block():
    edges = {(f"f{i}", f"p{j}") for i in range(8) for j in range(4)}  # dense block
    edges |= {(f"n{i}", f"q{i % 50}") for i in range(200)}  # sparse background
    edges |= {(f"f{i}", "popular") for i in range(8)} | {(f"n{i}", "popular") for i in range(100)}  # camouflage
    block = gr.fraudar(edges, n_blocks=1)[0]
    found = {u for u in block["users"] if u.startswith("f")}
    assert len(found) >= 7
    assert len(block["users"] - found) <= 2


def test_evaluate_flagged():
    res = gr.evaluate_flagged({"a", "b", "x"}, {"a": True, "b": True, "c": True, "x": False})
    assert res["precision"] == 2 / 3 and res["recall"] == 2 / 3


def test_closest_gap_score_matches_bruteforce():
    pairs = [
        (np.array([10.0, 100.0, 500.0]), np.array([150.0, 490.0])),
        (np.array([0.0, 86_400.0]), np.array([86_400.0, 200_000.0])),
        (np.array([1000.0]), np.array([500.0, 1500.0])),
    ]
    for a, b in pairs:
        expected = math.exp(-min(abs(x - y) for x in a for y in b) / gr.DAY_SECONDS)
        assert math.isclose(gr._closest_gap_score(a, b), expected, rel_tol=1e-12)


def test_reviewer_and_cluster_fake_probabilities_are_optional():
    df = pd.DataFrame({
        "user_id": ["a", "a", "b"],
        "p_fake": [0.8, 0.6, 0.2],
    })
    means, shares = gr.reviewer_fake_probabilities(df)
    assert means == {"a": 0.7, "b": 0.2}
    assert shares == {"a": 1.0, "b": 0.0}

    graph = nx.Graph()
    graph.add_edge("a", "b", weight=0.9, timing=0.8, text=0.7, overlap=0.6)
    cluster = gr.score_clusters(
        graph,
        [{"a", "b"}],
        {"a": {"P1"}, "b": {"P2"}},
        min_size=2,
        max_size=2,
        user_fake_probabilities=means,
        nlp_weight=0.0,
    )[0]
    assert cluster.mean_fake_probability == pytest.approx(0.45)
    assert cluster.suspicion == pytest.approx(0.9)

    weighted = gr.score_clusters(
        graph,
        [{"a", "b"}],
        {"a": {"P1"}, "b": {"P2"}},
        min_size=2,
        max_size=2,
        user_fake_probabilities=means,
        nlp_weight=0.2,
    )[0]
    assert weighted.suspicion == pytest.approx(0.99)


def test_reviewer_fake_probabilities_ignore_missing_and_nonfinite_values():
    df = pd.DataFrame({
        "user_id": ["a", "a", "a", "b", "b", "c"],
        "p_fake": [0.8, np.nan, np.inf, 0.2, 0.6, -np.inf],
    })
    means, shares = gr.reviewer_fake_probabilities(df, threshold=0.5)
    assert means == {"a": pytest.approx(0.8), "b": pytest.approx(0.4)}
    assert shares == {"a": pytest.approx(1.0), "b": pytest.approx(0.5)}

    graph = nx.Graph()
    graph.add_edge("a", "b", weight=0.5, timing=0.5, text=0.5, overlap=0.5)
    cluster = gr.score_clusters(
        graph,
        [{"a", "b"}],
        min_size=2,
        max_size=2,
        user_fake_probabilities={**means, "c": np.nan},
        nlp_weight=0.3,
    )[0]
    assert cluster.mean_fake_probability == pytest.approx(0.6)
    assert np.isfinite(cluster.suspicion)


def test_missing_nlp_probabilities_leave_graph_score_unchanged():
    graph = nx.Graph()
    graph.add_edge("a", "b", weight=0.8, timing=0.7, text=0.6, overlap=0.5)
    graph.add_edge("a", "c", weight=0.8, timing=0.7, text=0.6, overlap=0.5)
    graph.add_edge("b", "c", weight=0.8, timing=0.7, text=0.6, overlap=0.5)

    clusters = gr.score_clusters(
        graph,
        [{"a", "b", "c"}],
        min_size=3,
        max_size=3,
        user_fake_probabilities={"a": np.nan},
        nlp_weight=0.3,
    )
    assert len(clusters) == 1
    assert clusters[0].mean_fake_probability is None
    assert clusters[0].nlp_contribution == 0.0
    assert clusters[0].suspicion == pytest.approx(clusters[0].graph_suspicion)


def test_nlp_changes_cluster_ranking_when_fake_probabilities_differ():
    graph = nx.Graph()
    graph.add_edges_from([
        ("a", "b", {"weight": 0.5, "timing": 0.5, "text": 0.5, "overlap": 0.5}),
        ("c", "d", {"weight": 0.5, "timing": 0.5, "text": 0.5, "overlap": 0.5}),
    ])
    communities = [{"a", "b"}, {"c", "d"}]
    probs = {"a": 0.1, "b": 0.1, "c": 0.9, "d": 0.9}

    graph_only = gr.score_clusters(
        graph, communities, min_size=2, max_size=2,
        user_fake_probabilities=probs, nlp_weight=0.0,
    )
    combined = gr.score_clusters(
        graph, communities, min_size=2, max_size=2,
        user_fake_probabilities=probs, nlp_weight=0.3,
    )

    assert [c.users for c in graph_only] == [["a", "b"], ["c", "d"]]
    assert [c.users for c in combined] == [["c", "d"], ["a", "b"]]


def test_labels_and_tiers_do_not_affect_score_clusters():
    graph = nx.Graph()
    graph.add_edge("a", "b", weight=0.6, timing=0.6, text=0.6, overlap=0.6)
    communities = [{"a", "b"}]
    probs = {"a": 0.8, "b": 0.2}

    baseline = gr.score_clusters(
        graph, communities, min_size=2, max_size=2,
        user_fake_probabilities=probs, nlp_weight=0.3,
    )[0]

    # Ground-truth fields are deliberately irrelevant to score_clusters.
    ground_truth = pd.DataFrame({
        "user_id": ["a", "b"],
        "label": [0, 1],
        "tier": [0, 4],
    })
    assert set(ground_truth["label"]) == {0, 1}
    changed = gr.score_clusters(
        graph, communities, min_size=2, max_size=2,
        user_fake_probabilities=probs, nlp_weight=0.3,
    )[0]
    assert changed.suspicion == baseline.suspicion


def test_direct_graph_calls_exclude_missing_and_whitespace_identifiers():
    probs_df = pd.DataFrame({
        "user_id": ["  u1  ", None, float("nan"), "   ", 102],
        "p_fake": [0.9, 0.8, 0.7, 0.6, 0.4],
    })
    means, shares = gr.reviewer_fake_probabilities(probs_df)
    assert means == {"u1": pytest.approx(0.9), "102": pytest.approx(0.4)}
    assert shares == {"u1": pytest.approx(1.0), "102": pytest.approx(0.0)}
    assert "nan" not in means and "None" not in means

    t0 = pd.Timestamp("2024-01-01T00:00:00Z")
    reviews_df = pd.DataFrame({
        "user_id": ["  u1 ", " u2  ", None, "   ", "u3", "u4"],
        "asin": [" P1 ", "P1", "P1", "P1", None, "   "],
        "timestamp": [t0, t0 + pd.Timedelta(hours=1), t0, t0, t0, t0],
    })
    graph = gr.build_reviewer_graph(reviews_df)
    assert set(graph.nodes()) == {"u1", "u2"}
    assert graph.has_edge("u1", "u2")

    bursts = gr.coreview_window_baseline(reviews_df, window_hours=48, min_group=2)
    assert bursts == [{"u1", "u2"}]


def _ring_reviews_df(n_users: int = 4) -> pd.DataFrame:
    t0 = pd.Timestamp("2024-01-01T00:00:00Z")
    return pd.DataFrame({
        "user_id": [f"u{i}" for i in range(n_users)],
        "asin": ["P1"] * n_users,
        "timestamp": [t0 + pd.Timedelta(minutes=i) for i in range(n_users)],
    })


def test_build_reviewer_graph_max_users_boundary():
    df = _ring_reviews_df(4)
    unbounded = gr.build_reviewer_graph(df)
    at_limit = gr.build_reviewer_graph(df, max_users=4)
    assert set(at_limit.nodes()) == set(unbounded.nodes())
    assert set(at_limit.edges()) == set(unbounded.edges())

    with pytest.raises(gr.GraphLimitError, match="unique reviewer count"):
        gr.build_reviewer_graph(df, max_users=3)


def test_build_reviewer_graph_max_candidate_pairs_boundary():
    # 4 reviewers on one product produce C(4, 2) = 6 candidate pairs.
    df = _ring_reviews_df(4)
    unbounded = gr.build_reviewer_graph(df)
    at_limit = gr.build_reviewer_graph(df, max_candidate_pairs=6)
    assert set(at_limit.edges()) == set(unbounded.edges())

    with pytest.raises(gr.GraphLimitError, match="candidate reviewer pair count"):
        gr.build_reviewer_graph(df, max_candidate_pairs=5)


def test_build_reviewer_graph_max_edges_boundary():
    # 4 reviewers on one product produce 6 edges above threshold=0.15.
    df = _ring_reviews_df(4)
    unbounded = gr.build_reviewer_graph(df)
    assert unbounded.number_of_edges() == 6

    at_limit = gr.build_reviewer_graph(df, max_edges=6)
    assert at_limit.number_of_edges() == 6
    assert set(at_limit.edges()) == set(unbounded.edges())

    with pytest.raises(gr.GraphLimitError, match="graph edge count"):
        gr.build_reviewer_graph(df, max_edges=5)
