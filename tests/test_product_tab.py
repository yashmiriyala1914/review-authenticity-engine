import io

import pandas as pd
import pytest

from fraudscope.config import MAX_CSV_ROWS, MAX_UPLOAD_BYTES
from fraudscope.pipeline import PipelineValidationError
from fraudscope.ui import product_tab
from fraudscope.ui.product_tab import (
    MAX_GROUP_EXPANDERS,
    analysis_settings_snapshot,
    available_product_ids,
    group_csv_bytes,
    group_results_frame,
    individual_csv_bytes,
    individual_results_frame,
    prepare_uploaded_csv,
    read_uploaded_csv,
    results_are_stale,
)


def test_available_product_ids_are_sorted_and_unique():
    frame = pd.DataFrame({
        "asin": ["P2", None, "P1", "P2", "  "],
    })
    assert available_product_ids(frame) == ["P1", "P2"]


def test_available_product_ids_handles_missing_product_column():
    assert available_product_ids(pd.DataFrame({"text": ["review"]})) == []


def test_individual_results_exclude_ground_truth_fields():
    predictions = [{
        "text": "review",
        "user_id": "u1",
        "asin": "P1",
        "p_fake": 0.8,
        "p_genuine": 0.2,
        "predicted_label": "fake",
        "classification_threshold": 0.5,
        "label": 1,
        "tier": 4,
    }]
    frame = individual_results_frame(predictions)
    assert "label" not in frame.columns
    assert "tier" not in frame.columns
    assert frame.iloc[0]["p_fake"] == 0.8
    assert frame.iloc[0]["predicted_label"] == "fake"


def test_individual_results_empty_state():
    frame = individual_results_frame([])
    assert frame.empty
    assert "p_fake" in frame.columns
    assert "p_genuine" in frame.columns


def test_group_results_format_reviewers_and_shared_products():
    group_detection = {
        "groups": [{
            "cluster_id": 3,
            "reviewers": ["u1", "u2"],
            "reviewer_count": 2,
            "review_count": 4,
            "product_count": 2,
            "suspicion": 0.75,
            "graph_suspicion": 0.5,
            "mean_fake_probability": 0.8,
            "fake_probability_share": 0.5,
            "nlp_contribution": 0.24,
        }],
    }
    frame = group_results_frame(group_detection)
    assert frame.iloc[0]["reviewers"] == "u1; u2"
    assert frame.iloc[0]["shared_product_count"] == 2
    assert "product_count" not in frame.columns


class _FakeUpload(io.BytesIO):
    def __init__(self, content: bytes, size: int | None = None):
        super().__init__(content)
        self.name = "upload.csv"
        self.size = len(content) if size is None else size


def test_read_uploaded_csv_valid_file():
    upload = _FakeUpload(b"text,asin\nGreat keyboard,P1\n")
    frame = read_uploaded_csv(upload)
    assert len(frame) == 1
    assert frame.iloc[0]["text"] == "Great keyboard"


def test_read_uploaded_csv_rejects_oversized_before_reading(monkeypatch):
    def fail_read_csv(*args, **kwargs):
        raise AssertionError("pd.read_csv should not be called for oversized uploads")

    monkeypatch.setattr(pd, "read_csv", fail_read_csv)
    upload = _FakeUpload(b"text\nhello\n", size=MAX_UPLOAD_BYTES + 1)

    with pytest.raises(PipelineValidationError, match="MB limit"):
        read_uploaded_csv(upload)


def test_read_uploaded_csv_rejects_row_limit():
    rows = "\n".join(f"review {i}" for i in range(MAX_CSV_ROWS + 1))
    upload = _FakeUpload(f"text\n{rows}\n".encode())

    with pytest.raises(PipelineValidationError, match="row limit"):
        read_uploaded_csv(upload)


def test_render_clears_session_state_when_uploader_is_cleared(monkeypatch):
    info_messages = []
    stale_rendered = []

    class _FakeExpander:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _FakeSt:
        def __init__(self, upload_value):
            self._upload_value = upload_value
            self.session_state = {
                "product_upload_key": "old.csv:123",
                "product_analysis_result": {"summary": {"total_reviews": 1}},
            }

        def subheader(self, *args, **kwargs):
            pass

        def caption(self, *args, **kwargs):
            pass

        def file_uploader(self, *args, **kwargs):
            return self._upload_value

        def info(self, msg):
            info_messages.append(msg)

        def expander(self, *args, **kwargs):
            return _FakeExpander()

        def markdown(self, *args, **kwargs):
            pass

        def dataframe(self, *args, **kwargs):
            stale_rendered.append("dataframe")

        def selectbox(self, *args, **kwargs):
            return "All products"

        def slider(self, *args, value=0.5, **kwargs):
            return value

        def checkbox(self, *args, value=False, **kwargs):
            return value

        def button(self, *args, **kwargs):
            return False

        def metric(self, *args, **kwargs):
            stale_rendered.append("metric")

    fake_st = _FakeSt(upload_value=None)
    monkeypatch.setattr(product_tab, "st", fake_st)
    product_tab.render()

    assert "product_upload_key" not in fake_st.session_state
    assert "product_analysis_result" not in fake_st.session_state
    assert info_messages == ["Upload a CSV to begin product analysis."]
    assert stale_rendered == []

    fake_upload = _FakeUpload(b"text,asin\nGreat keyboard,P1\n")
    fake_st_with_file = _FakeSt(upload_value=fake_upload)
    monkeypatch.setattr(product_tab, "st", fake_st_with_file)
    product_tab.render()

    assert fake_st_with_file.session_state["product_upload_key"] == f"upload.csv:{fake_upload.size}"
    assert "product_analysis_result" not in fake_st_with_file.session_state
    assert stale_rendered == ["dataframe"]


def test_individual_csv_bytes_skips_empty_and_preserves_filtered_rows(monkeypatch):
    def fail_to_csv(*args, **kwargs):
        raise AssertionError("to_csv should not be called on empty DataFrame")

    monkeypatch.setattr(pd.DataFrame, "to_csv", fail_to_csv)
    assert individual_csv_bytes(individual_results_frame([])) == b""

    monkeypatch.undo()
    predictions = [
        {
            "text": "first fake",
            "p_fake": 0.9,
            "p_genuine": 0.1,
            "predicted_label": "fake",
            "classification_threshold": 0.5,
        },
        {
            "text": "second genuine",
            "p_fake": 0.1,
            "p_genuine": 0.9,
            "predicted_label": "genuine",
            "classification_threshold": 0.5,
        },
    ]
    frame = individual_results_frame(predictions)
    filtered = frame[frame["predicted_label"] == "fake"]
    csv_text = individual_csv_bytes(filtered).decode("utf-8")
    assert "first fake" in csv_text
    assert "second genuine" not in csv_text


def test_group_csv_bytes_caches_and_distinguishes_group_data(monkeypatch):
    groups_a = group_results_frame({
        "groups": [{
            "cluster_id": 1,
            "reviewers": ["u1", "u2"],
            "reviewer_count": 2,
            "review_count": 4,
            "product_count": 1,
            "suspicion": 0.8,
            "graph_suspicion": 0.5,
            "mean_fake_probability": 0.9,
            "fake_probability_share": 1.0,
            "nlp_contribution": 0.27,
        }]
    })
    groups_b = group_results_frame({
        "groups": [{
            "cluster_id": 2,
            "reviewers": ["u3", "u4"],
            "reviewer_count": 2,
            "review_count": 3,
            "product_count": 1,
            "suspicion": 0.4,
            "graph_suspicion": 0.3,
            "mean_fake_probability": 0.2,
            "fake_probability_share": 0.0,
            "nlp_contribution": 0.06,
        }]
    })

    expected_a = groups_a.to_csv(index=False).encode("utf-8")
    expected_b = groups_b.to_csv(index=False).encode("utf-8")

    orig_to_csv = pd.DataFrame.to_csv
    calls = []

    def counting_to_csv(self, *args, **kwargs):
        calls.append(len(self))
        return orig_to_csv(self, *args, **kwargs)

    group_csv_bytes.clear()
    monkeypatch.setattr(pd.DataFrame, "to_csv", counting_to_csv)
    try:
        out_a1 = group_csv_bytes(groups_a)
        out_a2 = group_csv_bytes(groups_a)
        out_b = group_csv_bytes(groups_b)

        assert out_a1 == expected_a
        assert out_a2 == expected_a
        assert out_b == expected_b
        assert len(calls) == 2
    finally:
        group_csv_bytes.clear()


def _make_groups(count: int) -> list[dict]:
    return [
        {
            "cluster_id": i,
            "reviewers": [f"u{i}a", f"u{i}b"],
            "reviewer_count": 2,
            "review_count": 4,
            "product_count": 1,
            "suspicion": round(1.0 - i * 0.001, 4),
            "graph_suspicion": 0.5,
            "mean_fake_probability": 0.8,
            "fake_probability_share": 1.0,
            "nlp_contribution": 0.24,
        }
        for i in range(count)
    ]


@pytest.mark.parametrize("count", [3, 50, 55])
def test_render_limits_group_expanders_while_keeping_full_table_and_csv(monkeypatch, count):
    assert MAX_GROUP_EXPANDERS == 50

    expander_labels = []
    captions = []
    dataframes = []
    downloads = {}

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _Col:
        def metric(self, *args, **kwargs):
            pass

    class _ColConfig:
        @staticmethod
        def ProgressColumn(*args, **kwargs):
            return None

        @staticmethod
        def NumberColumn(*args, **kwargs):
            return None

        @staticmethod
        def TextColumn(*args, **kwargs):
            return None

    fake_upload = _FakeUpload(b"text,asin\nGreat keyboard,P1\n")

    class _FakeSt:
        column_config = _ColConfig

        def __init__(self, groups_list):
            self.session_state = {
                "product_upload_key": f"upload.csv:{fake_upload.size}",
                "product_analysis_result": {
                    "summary": {
                        "total_reviews": 1,
                        "predicted_fake_count": 1,
                        "predicted_genuine_count": 0,
                        "fake_review_percentage": 100.0,
                    },
                    "individual_predictions": [
                        {
                            "text": "fake",
                            "p_fake": 0.9,
                            "p_genuine": 0.1,
                            "predicted_label": "fake",
                            "classification_threshold": 0.5,
                        }
                    ],
                    "group_detection": {
                        "available": True,
                        "graph": {
                            "nodes": 10,
                            "edges": 10,
                            "communities": count,
                            "candidate_clusters": count,
                        },
                        "embedding_status": "not_requested",
                        "groups": groups_list,
                    },
                },
            }

        def subheader(self, *args, **kwargs):
            pass

        def caption(self, text, *args, **kwargs):
            captions.append(text)

        def file_uploader(self, *args, **kwargs):
            fake_upload.seek(0)
            return fake_upload

        def expander(self, label, *args, **kwargs):
            if label.startswith("Group "):
                expander_labels.append(label)
            return _Ctx()

        def markdown(self, *args, **kwargs):
            pass

        def dataframe(self, df, *args, **kwargs):
            dataframes.append(df)

        def selectbox(self, *args, **kwargs):
            return "All products"

        def slider(self, *args, value=0.5, **kwargs):
            return value

        def checkbox(self, *args, value=False, **kwargs):
            return value

        def button(self, *args, **kwargs):
            return False

        def divider(self):
            pass

        def columns(self, n):
            return [_Col() for _ in range(n)]

        def text_input(self, *args, **kwargs):
            return ""

        def download_button(self, label, data, file_name, **kwargs):
            downloads[file_name] = data

        def success(self, *args, **kwargs):
            pass

        def write(self, *args, **kwargs):
            pass

    groups_list = _make_groups(count)
    fake_st = _FakeSt(groups_list)
    monkeypatch.setattr(product_tab, "st", fake_st)
    product_tab.render()

    assert len(expander_labels) == min(count, MAX_GROUP_EXPANDERS)
    assert "1 shared product" in expander_labels[0]
    assert "1 shared products" not in expander_labels[0]
    if count > MAX_GROUP_EXPANDERS:
        assert any("first 50 highest-suspicion" in c and "full list" in c for c in captions)
    else:
        assert not any("first 50 highest-suspicion" in c for c in captions)

    # Full table (preview + individual + groups) and full CSV download remain unchanged.
    groups_table = dataframes[-1]
    assert len(groups_table) == count
    csv_lines = downloads["suspicious_reviewer_groups.csv"].decode("utf-8").strip().splitlines()
    assert len(csv_lines) == count + 1
    assert csv_lines[0].startswith("cluster_id,reviewers,reviewer_count,review_count,shared_product_count,")


def test_prepare_uploaded_csv_caches_by_bytes_and_enforces_limits(monkeypatch):
    csv_a = b"text,asin\nGreat keyboard,P1\n"
    csv_b = b"text,asin\nBroken mouse,P2\n"

    orig_read_csv = pd.read_csv
    read_calls = []

    def counting_read_csv(*args, **kwargs):
        read_calls.append(kwargs.get("nrows"))
        return orig_read_csv(*args, **kwargs)

    prepare_uploaded_csv.clear()
    monkeypatch.setattr(pd, "read_csv", counting_read_csv)
    try:
        df_a1 = prepare_uploaded_csv(csv_a)
        df_a2 = prepare_uploaded_csv(csv_a)
        df_b = prepare_uploaded_csv(csv_b)

        assert read_calls == [MAX_CSV_ROWS + 1, MAX_CSV_ROWS + 1]
        assert df_a1["text"].tolist() == ["Great keyboard"]
        assert df_a2["text"].tolist() == ["Great keyboard"]
        assert df_b["text"].tolist() == ["Broken mouse"]
        assert df_b["asin"].tolist() == ["P2"]

        with pytest.raises(PipelineValidationError, match="MB limit"):
            prepare_uploaded_csv(b"x" * (MAX_UPLOAD_BYTES + 1))

        too_many_rows = "\n".join(f"review {i}" for i in range(MAX_CSV_ROWS + 1))
        with pytest.raises(PipelineValidationError, match="row limit"):
            prepare_uploaded_csv(f"text\n{too_many_rows}\n".encode())
    finally:
        prepare_uploaded_csv.clear()



def test_render_uses_getvalue_without_relying_on_stream_position(monkeypatch):
    previews = []

    class _FakeExpander:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    fake_upload = _FakeUpload(b"text,asin\nGreat keyboard,P1\n")
    fake_upload.seek(10)

    class _FakeSt:
        session_state = {}

        def subheader(self, *args, **kwargs):
            pass

        def caption(self, *args, **kwargs):
            pass

        def file_uploader(self, *args, **kwargs):
            return fake_upload

        def expander(self, *args, **kwargs):
            return _FakeExpander()

        def markdown(self, *args, **kwargs):
            pass

        def dataframe(self, df, *args, **kwargs):
            previews.append(df)

        def selectbox(self, *args, **kwargs):
            return "All products"

        def slider(self, *args, value=0.5, **kwargs):
            return value

        def checkbox(self, *args, value=False, **kwargs):
            return value

        def button(self, *args, **kwargs):
            return False

    prepare_uploaded_csv.clear()
    monkeypatch.setattr(product_tab, "st", _FakeSt())
    try:
        product_tab.render()
        assert fake_upload.tell() == 10
        assert len(previews) == 1
        assert previews[0]["text"].tolist() == ["Great keyboard"]
    finally:
        prepare_uploaded_csv.clear()



def test_prepare_uploaded_csv_then_analyze_with_alias_columns():
    from fraudscope.pipeline import analyze_application_csv

    csv_bytes = (
        b"review_id,product_id,reviewer_id,rating,timestamp,review_text\n"
        b"1,P1,u1,5,2025-01-01T00:00:00Z,Amazing fake product\n"
        b"2,P1,u2,4,2025-01-01T01:00:00Z,Solid genuine keyboard\n"
    )
    prepare_uploaded_csv.clear()
    try:
        prepared = prepare_uploaded_csv(csv_bytes)
        result = analyze_application_csv(
            source=prepared,
            score_fn=lambda texts, model_id, batch_size: [0.9 if "fake" in t else 0.1 for t in texts],
        )
        assert result["summary"]["total_reviews"] == 2
        assert result["summary"]["predicted_fake_count"] == 1
        assert result["summary"]["predicted_genuine_count"] == 1
        assert [r["user_id"] for r in result["individual_predictions"]] == ["u1", "u2"]
        assert [r["asin"] for r in result["individual_predictions"]] == ["P1", "P1"]
    finally:
        prepare_uploaded_csv.clear()



def test_results_are_stale_detects_each_setting_change():
    baseline = analysis_settings_snapshot(None, 0.5, 0.3, False)
    assert results_are_stale(None, baseline) is False
    assert results_are_stale(baseline, analysis_settings_snapshot(None, 0.5, 0.3, False)) is False
    assert results_are_stale(baseline, analysis_settings_snapshot("P1", 0.5, 0.3, False)) is True
    assert results_are_stale(baseline, analysis_settings_snapshot(None, 0.7, 0.3, False)) is True
    assert results_are_stale(baseline, analysis_settings_snapshot(None, 0.5, 0.5, False)) is True
    assert results_are_stale(baseline, analysis_settings_snapshot(None, 0.5, 0.3, True)) is True


def test_render_warns_on_stale_settings_and_clears_on_rerun(monkeypatch):
    warnings = []
    metrics_seen = []

    class _Ctx:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class _Col:
        def metric(self, label, value):
            metrics_seen.append((label, value))

    class _ColConfig:
        @staticmethod
        def ProgressColumn(*args, **kwargs):
            return None

        @staticmethod
        def NumberColumn(*args, **kwargs):
            return None

        @staticmethod
        def TextColumn(*args, **kwargs):
            return None

    fake_upload = _FakeUpload(b"text,asin\nGreat keyboard,P1\n")

    class _FakeSt:
        column_config = _ColConfig

        def __init__(self, state, selected="All products", threshold=0.5, run_clicked=False):
            self.session_state = state
            self._selected = selected
            self._threshold = threshold
            self._run_clicked = run_clicked

        def subheader(self, *args, **kwargs):
            pass

        def caption(self, *args, **kwargs):
            pass

        def file_uploader(self, *args, **kwargs):
            return fake_upload

        def expander(self, *args, **kwargs):
            return _Ctx()

        def markdown(self, *args, **kwargs):
            pass

        def dataframe(self, *args, **kwargs):
            pass

        def selectbox(self, *args, **kwargs):
            return self._selected

        def slider(self, label, *args, value=0.5, **kwargs):
            return self._threshold if "threshold" in label.lower() else value

        def checkbox(self, *args, value=False, **kwargs):
            return value

        def button(self, *args, **kwargs):
            return self._run_clicked

        def spinner(self, *args, **kwargs):
            return _Ctx()

        def divider(self):
            pass

        def columns(self, n):
            return [_Col() for _ in range(n)]

        def text_input(self, *args, **kwargs):
            return ""

        def download_button(self, *args, **kwargs):
            pass

        def warning(self, msg):
            warnings.append(msg)

        def info(self, *args, **kwargs):
            pass

    class _FakeRuntime:
        @staticmethod
        def score_fake_probabilities(texts):
            return [0.2 for _ in texts]

    prepare_uploaded_csv.clear()
    monkeypatch.setattr(product_tab, "get_model_runtime", lambda *args: _FakeRuntime())
    try:
        state = {}

        # 1. Before first analysis: no stale warning.
        monkeypatch.setattr(product_tab, "st", _FakeSt(state))
        product_tab.render()
        assert not any("settings have changed" in w for w in warnings)
        assert "product_analysis_result" not in state

        # 2. Run analysis: stores settings & results, no stale warning.
        monkeypatch.setattr(product_tab, "st", _FakeSt(state, threshold=0.5, run_clicked=True))
        product_tab.render()
        assert not any("settings have changed" in w for w in warnings)
        assert state["product_analysis_settings"]["threshold"] == 0.5
        assert "product_analysis_result" in state

        # 3. Change threshold without rerunning: warning shown, previous results stay visible.
        warnings.clear()
        metrics_seen.clear()
        monkeypatch.setattr(product_tab, "st", _FakeSt(state, threshold=0.7, run_clicked=False))
        product_tab.render()
        assert any("settings have changed" in w for w in warnings)
        assert any(label == "Total reviews" for label, _ in metrics_seen)

        # 4. Rerun with new setting: settings updated and stale warning cleared.
        warnings.clear()
        monkeypatch.setattr(product_tab, "st", _FakeSt(state, threshold=0.7, run_clicked=True))
        product_tab.render()
        assert not any("settings have changed" in w for w in warnings)
        assert state["product_analysis_settings"]["threshold"] == 0.7
    finally:
        prepare_uploaded_csv.clear()


def test_prepare_uploaded_csv_utf8_bom():
    prepare_uploaded_csv.clear()
    try:
        raw = "text,asin\nGreat battery,P1\n".encode("utf-8-sig")
        frame = prepare_uploaded_csv(raw)
        assert list(frame.columns) == ["text", "asin"]
        assert frame.iloc[0]["text"] == "Great battery"
    finally:
        prepare_uploaded_csv.clear()


def test_prepare_uploaded_csv_cp1252():
    prepare_uploaded_csv.clear()
    try:
        text = "Don’t buy — defective!"
        raw = f"review_text,product_id\n\"{text}\",P2\n".encode("cp1252")
        frame = prepare_uploaded_csv(raw)
        assert frame.iloc[0]["text"] == text
        assert frame.iloc[0]["asin"] == "P2"
        assert "\ufffd" not in frame.iloc[0]["text"]
    finally:
        prepare_uploaded_csv.clear()


def test_prepare_uploaded_csv_unsupported_encoding_raises_clear_error():
    prepare_uploaded_csv.clear()
    try:
        with pytest.raises(PipelineValidationError, match="resave the file as UTF-8"):
            prepare_uploaded_csv(b"text\n\x81\x8d\x8f\n")
    finally:
        prepare_uploaded_csv.clear()


def test_read_uploaded_csv_cp1252_rewinds_stream():
    text = "Café quality — won’t regret it"
    upload = _FakeUpload(f"text,asin\n\"{text}\",P1\n".encode("cp1252"))
    frame = read_uploaded_csv(upload)
    assert frame.iloc[0]["text"] == text


def test_prepare_uploaded_csv_utf8_parses_only_once(monkeypatch):
    prepare_uploaded_csv.clear()
    calls = []
    real_read_csv = pd.read_csv

    def counting_read_csv(*args, **kwargs):
        calls.append(kwargs.get("encoding"))
        return real_read_csv(*args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", counting_read_csv)
    try:
        frame = prepare_uploaded_csv(b"text,asin\nSolid product,P1\n")
        assert len(frame) == 1
        assert calls == ["utf-8-sig"]
    finally:
        prepare_uploaded_csv.clear()

