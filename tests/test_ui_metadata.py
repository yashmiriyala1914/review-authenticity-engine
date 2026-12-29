from pathlib import Path

from fraudscope.config import HF_MODEL_ID, MODEL_URL, RESULTS_DIR

ROOT = Path(__file__).resolve().parent.parent


def test_model_url_points_to_v2_repository():
    assert MODEL_URL == "https://huggingface.co/yaswanthmiriyala/review-authenticity-engine-v2"
    assert MODEL_URL == f"https://huggingface.co/{HF_MODEL_ID}"


def test_app_header_uses_current_model_url():
    app_src = (ROOT / "app.py").read_text(encoding="utf-8")
    assert "MODEL_URL" in app_src
    assert "v2" in app_src


def test_score_tab_has_no_stale_v1_training_claims():
    src = (ROOT / "fraudscope" / "ui" / "score_tab.py").read_text(encoding="utf-8")
    assert "planted synthetic fakes" not in src.lower()
    assert "trained on synthetic fakes only" not in src.lower()
    assert "v2" in src
    assert "temperature scaling" in src.lower()
    assert "review-level" in src.lower()


def test_method_tab_distinguishes_historical_v1_from_v2_and_preserves_results():
    src = (ROOT / "fraudscope" / "ui" / "method_tab.py").read_text(encoding="utf-8")
    assert "historical v1" in src.lower()
    assert "yaswanthmiriyala/review-authenticity-engine-v2" in src
    assert "temperature" in src.lower()
    assert "graph edge weights" in src.lower()
    assert "results/" in src
    assert (RESULTS_DIR / "baselines_rings.json").is_file()
    assert (RESULTS_DIR / "text_eval_rings.json").is_file()
    assert (RESULTS_DIR / "text_eval_ott.json").is_file()


def test_product_tab_explains_nlp_graph_and_embedding_roles():
    src = (ROOT / "fraudscope" / "ui" / "product_tab.py").read_text(encoding="utf-8")
    low = " ".join(src.replace('"\n', " ").replace('"', " ").lower().split())
    assert "evaluates each review individually" in low
    assert "classification threshold" in low
    assert "independently examines reviewer relationships" in low
    assert "predicted as genuine by nlp can still belong to a suspicious reviewer group" in low
    assert "minilm embeddings contribute to graph edge similarity only" in low
    assert "not confirmed fraud" in low


def test_rings_tab_explains_coordination_vs_nlp_and_labels_sources():
    src = (ROOT / "fraudscope" / "ui" / "rings_tab.py").read_text(encoding="utf-8")
    low = src.lower()
    assert "data source: live analysis" in low
    assert "data source: research benchmark" in low
    assert "detected_rings.json" in low
    assert "suspicious coordination patterns, not confirmed fraud" in low
    assert "separate measurements" in low
    assert "timing proximity" in low
