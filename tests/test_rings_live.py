import pandas as pd
import pytest

from fraudscope.ui import rings_tab
from fraudscope.ui.rings_tab import (
    BENCHMARK_SOURCE,
    LIVE_SOURCE,
    build_live_cluster_reviews,
    build_live_groups_table,
    build_live_reviews_table,
)


def _sample_live_result(cluster_id: int = 1, reviewers: list[str] | None = None) -> dict:
    members = reviewers if reviewers is not None else ["u1", "u2"]
    return {
        "product_id": "P1",
        "summary": {
            "total_reviews": 4,
            "predicted_fake_count": 3,
            "predicted_genuine_count": 1,
            "fake_review_percentage": 75.0,
        },
        "individual_predictions": [
            {
                "text": "Great item buy now",
                "p_fake": 0.9,
                "p_genuine": 0.1,
                "predicted_label": "fake",
                "classification_threshold": 0.5,
                "user_id": "u1",
                "asin": "P1",
                "timestamp": "2024-01-01T00:00:00+00:00",
                "rating": 5.0,
            },
            {
                "text": "Works well for me",
                "p_fake": 0.2,
                "p_genuine": 0.8,
                "predicted_label": "genuine",
                "classification_threshold": 0.5,
                "user_id": "u2",
                "asin": "P1",
                "timestamp": "2024-01-01T01:00:00+00:00",
                "rating": 4.0,
            },
            {
                "text": "Unrelated reviewer",
                "p_fake": 0.1,
                "p_genuine": 0.9,
                "predicted_label": "genuine",
                "classification_threshold": 0.5,
                "user_id": "u99",
                "asin": "P2",
                "timestamp": "2024-01-02T00:00:00+00:00",
                "rating": 5.0,
            },
            {
                "text": "Missing user id row",
                "p_fake": 0.8,
                "p_genuine": 0.2,
                "predicted_label": "fake",
                "classification_threshold": 0.5,
                "user_id": None,
                "asin": "P1",
            },
        ],
        "group_detection": {
            "available": True,
            "reason": None,
            "embedding_status": "not_requested",
            "embedding_warning": None,
            "graph": {
                "nodes": 2,
                "edges": 1,
                "communities": 1,
                "candidate_clusters": 1,
            },
            "groups": [
                {
                    "cluster_id": cluster_id,
                    "reviewers": members,
                    "reviewer_count": len(members),
                    "product_count": 1,
                    "review_count": 2,
                    "suspicion": 0.72,
                    "graph_suspicion": 0.55,
                    "mean_fake_probability": 0.55,
                    "fake_probability_share": 0.5,
                    "nlp_contribution": 0.17,
                }
            ],
        },
    }


def test_build_live_cluster_reviews_joins_by_reviewer_id():
    result = _sample_live_result()
    group = result["group_detection"]["groups"][0]
    joined = build_live_cluster_reviews(group, result["individual_predictions"])
    assert [r["user_id"] for r in joined] == ["u1", "u2"]

    # Numeric reviewer IDs in predictions also match string IDs in groups.
    numeric_preds = [{"user_id": 101, "text": "r1"}, {"user_id": 202, "text": "r2"}]
    assert build_live_cluster_reviews({"reviewers": ["101"]}, numeric_preds) == [{"user_id": 101, "text": "r1"}]
    assert build_live_cluster_reviews({"reviewers": []}, numeric_preds) == []
    assert build_live_cluster_reviews({}, []) == []


def test_build_live_groups_and_reviews_tables():
    result = _sample_live_result()
    groups_table = build_live_groups_table(result["group_detection"]["groups"])
    assert list(groups_table.columns) == [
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
    assert groups_table.iloc[0]["Cluster ID"] == 1
    assert groups_table.iloc[0]["Suspicion score"] == pytest.approx(0.72)
    assert build_live_groups_table([]).empty

    reviews_table = build_live_reviews_table(
        build_live_cluster_reviews(result["group_detection"]["groups"][0], result["individual_predictions"])
    )
    assert list(reviews_table.columns) == [
        "Predicted label",
        "Fake probability",
        "Review text",
        "Rating",
        "Reviewer ID",
        "Product ID",
        "Timestamp",
    ]
    assert len(reviews_table) == 2
    assert build_live_reviews_table([]).empty

    # Handles missing optional columns safely.
    minimal = build_live_reviews_table([{"text": "only text"}])
    assert minimal.iloc[0]["Predicted label"] == "unknown"
    assert pd.isna(minimal.iloc[0]["Reviewer ID"])


def test_render_source_selector_and_updates_on_new_live_result(monkeypatch):
    calls = []

    class _FakeSt:
        def __init__(self, session_state, force_choice=None):
            self.session_state = session_state
            self._force_choice = force_choice

        def radio(self, label, options, index=0, **kwargs):
            chosen = self._force_choice if self._force_choice is not None else options[index]
            calls.append(("default", options[index], "chosen", chosen))
            return chosen

    monkeypatch.setattr(rings_tab, "_render_live", lambda res: calls.append(("live", res)))
    monkeypatch.setattr(rings_tab, "_render_benchmark", lambda: calls.append(("benchmark", None)))

    # No live result -> defaults to Research Benchmark.
    monkeypatch.setattr(rings_tab, "st", _FakeSt({}))
    rings_tab.render()
    assert calls[-2] == ("default", BENCHMARK_SOURCE, "chosen", BENCHMARK_SOURCE)
    assert calls[-1] == ("benchmark", None)

    # Live result present -> defaults to Live Analysis.
    live_res = _sample_live_result(cluster_id=7)
    monkeypatch.setattr(rings_tab, "st", _FakeSt({"product_analysis_result": live_res}))
    rings_tab.render()
    assert calls[-2] == ("default", LIVE_SOURCE, "chosen", LIVE_SOURCE)
    assert calls[-1] == ("live", live_res)

    # Manual switch back to Research Benchmark still works.
    monkeypatch.setattr(
        rings_tab,
        "st",
        _FakeSt({"product_analysis_result": live_res}, force_choice=BENCHMARK_SOURCE),
    )
    rings_tab.render()
    assert calls[-1] == ("benchmark", None)


def test_render_live_handles_empty_unavailable_and_new_cluster_id(monkeypatch):
    infos = []
    warnings = []
    subheaders = []
    writes = []

    class _ColConfig:
        @staticmethod
        def NumberColumn(*args, **kwargs):
            return None

        @staticmethod
        def ProgressColumn(*args, **kwargs):
            return None

        @staticmethod
        def TextColumn(*args, **kwargs):
            return None

    class _Col:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeSt:
        column_config = _ColConfig

        def __init__(self, session_state):
            self.session_state = session_state

        def info(self, msg):
            infos.append(msg)

        def warning(self, msg):
            warnings.append(msg)

        def markdown(self, *args, **kwargs):
            pass

        def caption(self, *args, **kwargs):
            pass

        def subheader(self, text, *args, **kwargs):
            subheaders.append(text)

        def write(self, text, *args, **kwargs):
            writes.append(text)

        def columns(self, *args, **kwargs):
            return [_Col(), _Col()]

        def altair_chart(self, *args, **kwargs):
            pass

        def dataframe(self, *args, **kwargs):
            pass

        def divider(self):
            pass

    # 1. None live result -> empty state.
    monkeypatch.setattr(rings_tab, "st", _FakeSt({}))
    rings_tab._render_live(None)
    assert any("No live analysis results yet" in m for m in infos)

    # 2. Unavailable graph metadata -> warning state.
    monkeypatch.setattr(rings_tab, "st", _FakeSt({}))
    rings_tab._render_live({
        "summary": {"total_reviews": 2, "predicted_fake_count": 1, "fake_review_percentage": 50.0},
        "group_detection": {"available": False, "reason": "missing graph metadata: timestamp", "groups": []},
    })
    assert any("missing graph metadata: timestamp" in m for m in warnings)

    # 3. Available but empty groups -> empty clusters message.
    empty_groups = _sample_live_result()
    empty_groups["group_detection"]["groups"] = []
    monkeypatch.setattr(rings_tab, "st", _FakeSt({}))
    rings_tab._render_live(empty_groups)
    assert any("No coordinated reviewer groups" in m for m in infos)

    # 4. New Product Analysis updates selected cluster cleanly.
    st_state = {"live_selected_cluster": 999}
    monkeypatch.setattr(rings_tab, "st", _FakeSt(st_state))
    rings_tab._render_live(_sample_live_result(cluster_id=42, reviewers=["u1", "u2"]))
    assert st_state["live_selected_cluster"] == 42
    assert subheaders == ["Live Cluster 42"]
    assert writes == ["Reviewers: u1, u2"]
