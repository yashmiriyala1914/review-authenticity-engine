# Existing Project Audit: `review-authenticity-engine`

**Audit Date:** 2026-12-11  
**Repository:** `https://github.com/smitkohale/review-authenticity-engine` (branch `main`, commit `0beb586`)  
**Status:** Read-only audit complete. No existing code was modified or deleted.

---

## 1. Repository Structure & Existing Functionality

### 1.1 Folder & File Layout

```text
review-authenticity-engine/
├── app.py                                   # Streamlit entry point (3 tabs)
├── detected_rings.json                      # Static export of 132 clusters (768 KB, legacy notebook output)
├── review-authenticity-engine-training.ipynb# Original Kaggle training notebook (27 cells, outputs cleared)
├── MODEL_CARD.md                            # Hugging Face model card & documented limitations
├── README.md                                # Project overview, audit summary, reproduction commands
├── pyproject.toml                           # Ruff (py311, line-length=120) & pytest config
├── requirements.txt                         # Runtime dependencies for Streamlit app
├── requirements-dev.txt                     # Evaluation, benchmark, lint, and test dependencies
├── runtime.txt                              # python-3.11
├── .streamlit/config.toml                   # Light theme, IBM Plex Sans/Mono, minimal toolbar
├── .devcontainer/devcontainer.json          # Dev container configuration
├── .github/workflows/
│   ├── ci.yml                               # Torch-free CI: ruff check + pytest on Python 3.11
│   └── keep-awake.yml                       # Scheduled ping to keep Streamlit Community Cloud awake
├── assets/
│   └── architecture-diagram.png             # Architecture visual
├── fraudscope/                              # Core Python package (v0.2.0)
│   ├── __init__.py
│   ├── config.py                            # Paths, MODEL_ID, MAX_LENGTH=128, thresholds, URLs
│   ├── model.py                             # Lazy-imported DistilBERT loader, inference, SHAP, verdict bands
│   ├── graph.py                             # Reviewer graph builder, Louvain, suspicion scoring, 48h & FRAUDAR baselines
│   ├── rings.py                             # Cluster JSON loader, risk bands, degenerate-text detector, filtering
│   ├── datasets.py                          # Loaders for rings, Ott et al., Salminen et al., generic CSV
│   ├── synthetic.py                         # Synthetic ring planting (tiers 1–3 + evasion tier 4 + camouflage)
│   ├── attacks.py                           # 6 meaning-preserving text perturbations (RAID-style)
│   ├── metrics.py                           # Pure-NumPy ROC-AUC, PR-AUC, Recall@FPR, ECE, Brier, reliability curve
│   ├── audit.py                             # Per-tier length, uniqueness, degenerate-text, first-word stats
│   └── ui/
│       ├── __init__.py
│       ├── palette.py                       # Semantic color palette & Altair scales
│       ├── style.py                         # Custom CSS injected into Streamlit
│       ├── html_parts.py                    # Unit-testable HTML builders (token_highlight, stat_tiles, chip, legend)
│       ├── score_tab.py                     # Tab 1: Single-review scoring, SHAP explanation, edit stress-test
│       ├── rings_tab.py                     # Tab 2: Interactive cluster explorer, scatter, bipartite graph, table
│       └── method_tab.py                    # Tab 3: Audit findings, baselines, OOD, robustness & graph benchmarks
├── results/                                 # Precomputed JSON evaluation outputs consumed by Tab 3
│   ├── baselines_rings.json
│   ├── text_eval_rings.json
│   ├── text_eval_ott.json
│   ├── graph_benchmark_amazon.json
│   └── graph_benchmark_yelpchi.json
├── scripts/                                 # CLI evaluation, graph, benchmark, and generation scripts
│   ├── evaluate_text.py                     # Evaluates text classifier + 6 adversarial attacks
│   ├── baselines.py                         # 5-fold text-grouped CV for surface-only & TF-IDF+LR baselines
│   ├── build_graph.py                       # Reviewer graph pipeline, ablations, baselines, JSON export
│   ├── benchmark_graph.py                   # YelpChi & Amazon (.mat) HistGradientBoosting graph benchmark
│   └── generate_fakes.py                    # Instruction-tuned LLM fake review generator with quality gate
└── tests/                                   # Torch-free pytest suite
    ├── conftest.py
    ├── test_attacks_and_model.py
    ├── test_graph.py
    ├── test_html_parts.py
    ├── test_metrics.py
    └── test_rings.py
```

### 1.2 Current Functionality Summary

The repository implements a dual-layer fake review detection research prototype (**Review Authenticity Engine**):

1. **Text Layer (`fraudscope/model.py`, `fraudscope/attacks.py`)**:
   - Loads `Smitvkohale/review-authenticity-engine` (fine-tuned `distilbert-base-uncased`, `MAX_LENGTH = 128`) from Hugging Face (or local `MODEL_PATH`).
   - Maps fake probability into 3 verdict bands: `<= 0.35` (`genuine`), `0.35–0.65` (`uncertain`), `>= 0.65` (`fake`).
   - Computes token-level SHAP attributions (`shap.Explainer` with `shap.maskers.Text`).
   - Stress-tests single reviews against 6 meaning-preserving perturbations (`typos`, `homoglyphs`, `synonym_swap`, `add_flaw_sentence`, `lowercase_no_punct`, `word_dropout`).

2. **Behaviour / Graph Layer (`fraudscope/graph.py`, `scripts/build_graph.py`, `scripts/benchmark_graph.py`)**:
   - Builds an undirected reviewer-to-reviewer graph (`build_reviewer_graph`) where edge weight combines:
     - **Timing:** $\exp(-\Delta t / 86400)$ for the closest review pair on a shared product (`0.4` default weight).
     - **Text similarity:** cosine similarity of reviewers' mean MiniLM embeddings (`0.3` default weight).
     - **Product overlap:** Jaccard similarity of reviewed product sets (`0.3` default weight).
   - Skips products with `> 60` reviewers (`max_product_reviewers`) and filters edges below `edge_threshold = 0.15`.
   - Runs NetworkX Louvain community detection (`detect_communities`) and ranks clusters (`score_clusters`) by an unsupervised suspicion score ($\text{density} \times \text{mean\_weight}$).
   - Includes two baselines (`coreview_window_baseline` for 48-hour windows, and `fraudar` dense bipartite block peeling) plus a supervised multi-relation graph benchmark (`benchmark_graph.py` using `HistGradientBoostingClassifier` with mean-aggregated neighbour features).

3. **Web UI (`app.py`, `fraudscope/ui/`)**:
   - **Tab 1 ("Score a review"):** Paste or pick an example review, inspect DistilBERT verdict, SHAP word highlights/top-10 bar chart, and interactive perturbation stress-test.
   - **Tab 2 ("Coordinated clusters"):** Browse 132 pre-exported clusters from `detected_rings.json`, filter by search/fake share/degenerate text, and inspect cluster bipartite reviewer–product graphs.
   - **Tab 3 ("Method and results"):** Visualizes the self-audit results from `results/*.json` (length distributions, shortcut baselines, attack drops, Ott et al. failure, YelpChi/Amazon graph benchmarks).

---

## 2. Reusable Assets Inventory

| Category | Asset / File | Symbol(s) / Content | Reusability Assessment |
| :--- | :--- | :--- | :--- |
| **ML Inference & XAI** | `fraudscope/model.py` | `load_model`, `make_predict_fn`, `make_explainer`, `explain_tokens`, `verdict_for` | **High.** Clean lazy-import pattern keeps tests/CI fast. Can be generalized beyond `DistilBertForSequenceClassification` to `AutoModelForSequenceClassification` / longer context models. |
| **Graph & Ring Detection** | `fraudscope/graph.py` | `EdgeWeights`, `Cluster`, `build_reviewer_graph`, `detect_communities`, `score_clusters`, `coreview_window_baseline`, `fraudar`, `evaluate_flagged`, `precision_at_k` | **Very High.** Well-structured, label-free ranking, solid baselines, and unit-tested. |
| **Graph ML Benchmark** | `scripts/benchmark_graph.py` | `mean_neighbour`, `HistGradientBoostingClassifier` multi-relation pipeline | **High.** Already achieves PR-AUC `0.879` (YelpChi) and `0.928` (Amazon). Reusable as a feature-engineering pattern for production graph scoring. |
| **Shortcut Baselines** | `scripts/baselines.py` | `surface_features`, TF-IDF + LR with `GroupKFold` | **High.** Essential sanity check for any new training dataset. |
| **Synthetic & LLM Data** | `fraudscope/synthetic.py`, `scripts/generate_fakes.py` | `RingConfig`, `plant_rings`, `make_toy_reviews`, `build_prompt`, `passes` | **High.** Supports evasion (tier 4) and camouflage attacks, plus LLM generation with quality/similarity gates. |
| **Dataset Loaders** | `fraudscope/datasets.py` | `load_ring_reviews`, `load_ott`, `load_salminen`, `load_csv`, `load` | **High.** Unified `(text, label, source)` schema. |
| **Metrics & Audit** | `fraudscope/metrics.py`, `fraudscope/audit.py`, `fraudscope/rings.py` | `binary_report`, `recall_at_fpr`, `expected_calibration_error`, `text_audit`, `is_low_quality_review` | **Very High.** Pure NumPy/Pandas, thoroughly tested, no heavy dependencies. |
| **Adversarial Attacks** | `fraudscope/attacks.py` | `ATTACKS`, `apply_attack` (6 perturbations) | **High.** Deterministic and ready for robustness evaluation. |
| **UI Components** | `fraudscope/ui/html_parts.py`, `palette.py`, `style.py`, `*_tab.py` | `token_highlight`, `stat_tiles`, `legend`, Altair chart builders | **Very High.** Cohesive visual system; HTML helpers are decoupled from Streamlit and unit-tested. |

---

## 3. Gap Analysis: Existing Features vs. Review Authenticity Engine Requirements

| Requirement Area | Current State in Repo | Gap / Limitation |
| :--- | :--- | :--- |
| **1. Generalizable Text Classifier** | `Smitvkohale/review-authenticity-engine` (DistilBERT, `MAX_LENGTH=128`) trained on Amazon Electronics + broken Pegasus tier-3 word salad. | **Critical gap.** Overfits to surface length/punctuation (`surface_only` gets `0.958` ROC-AUC). Outputs `96–97%` fake when all words are masked. Fails on Ott et al. human fakes (`0.0%` recall, `0.592` ROC-AUC) and drops from `99.9%` to `43.6%` recall when one minor complaint sentence is appended. |
| **2. Fluent Synthetic / LLM Training Data** | `scripts/generate_fakes.py` exists, and `fraudscope/synthetic.py` has tier 4 evasion + camouflage. | **Incomplete.** No regenerated dataset or retrained model exists yet; `review-authenticity-engine-training.ipynb` still reflects the old Pegasus pipeline. |
| **3. Unified Text + Behaviour Fusion** | Text (`model.py`) and Behaviour (`graph.py`) are completely separate pipelines. | **Missing.** No combined model/ensemble fusing per-review text probability with reviewer/graph/neighbour features (item #5 in `README.md` "Next experiments"). |
| **4. Live / Interactive Graph & Batch Analysis** | Tab 1 scores 1 review at a time; Tab 2 displays static `detected_rings.json` (132 clusters from the old notebook). | **Missing.** Users cannot upload a CSV/Parquet of reviews in the UI to run live batch text scoring, live graph construction, ring detection, or export results. |
| **5. Reproducible Training Pipeline** | Training code is only inside `review-authenticity-engine-training.ipynb` (outputs cleared, Kaggle paths hardcoded). | **Missing.** No CLI training script (`scripts/train_text.py`) with text-grouped splits, length-matching, calibration, or model export. |
| **6. Local Data & Graph Eval Artifacts** | `results/` has `baselines_rings.json`, `text_eval_rings.json`, `text_eval_ott.json`, `graph_benchmark_*.json`. | **Incomplete.** No `results/graph_eval_*.json` (so Tab 3 falls back to hardcoded text for the graph comparison table), no `text_eval_salminen.json`, and no `data/` directory locally. |

---

## 4. Identified Bugs, Technical Debt & Dependency Issues

### 4.1 Code & Data Bugs / Edge Cases

1. **Stale & Label-Biased `detected_rings.json`:**
   - Contains `FAKEUSER...` IDs (legacy notebook format, whereas `fraudscope/synthetic.py` and `tests/test_graph.py` enforce random hex `A...` IDs that do not leak labels).
   - Filtered by `fake_ratio > 0.5` using ground-truth labels and lacks the `suspicion` field produced by `scripts/build_graph.py`.
2. **Causal LLM Padding Bug in `scripts/generate_fakes.py`:**
   - Line 78–94 loads `AutoTokenizer` with `padding_side = "left"` and calls `tok(prompts, padding=True)`, but never sets `tok.pad_token = tok.eos_token` when `tok.pad_token is None`. Many instruction-tuned models (e.g., Llama, Mistral, Qwen variants) have no default `pad_token` and will raise a `ValueError` during batched tokenization.
   - Line 80 uses `torch_dtype=torch.float16`, which is deprecated in newer `transformers` in favor of `dtype=torch.float16`.
3. **Empty Dataset Edge Case in `fraudscope/datasets.py`:**
   - `load_ring_reviews()` returns `pd.DataFrame(rows)` with only `df["source"] = "rings"` if `detected_rings.json` is missing or empty, which will raise a `KeyError: 'text'` in `scripts/evaluate_text.py`, `scripts/baselines.py`, or `fraudscope/audit.py`.
4. **Input Truncation at 128 Tokens (`fraudscope/config.py`):**
   - `MAX_LENGTH = 128` truncates longer genuine and OOD reviews (e.g., Ott et al. averages ~150 words), losing tail context such as appended flaw sentences or genuine details.
5. **Performance Bottleneck in `fraudscope/graph.py`:**
   - `_closest_gap_score(a, b)` (line 118) uses a nested Python generator `min(abs(x - y) for x in a for y in b)` instead of a two-pointer or vectorized NumPy/searchsorted computation. On large graphs, this adds avoidable overhead.
6. **Duplicated UI Constants:**
   - Attack display names (`EDIT_LABELS` in `fraudscope/ui/score_tab.py` and `names` in `fraudscope/ui/method_tab.py`) are duplicated across two files.
7. **SHAP Token Aggregation in `fraudscope/ui/score_tab.py`:**
   - `_top_words_chart` merges tokens by `token.strip()`, which can collapse distinct subword pieces or punctuation-adjacent tokens into misleadingly summed bars.

### 4.2 Dependencies & Environment Observations

1. **Unused Dependency in `requirements.txt`:**
   - `python-louvain==0.16` is listed in `requirements.txt`, but the codebase uses NetworkX's built-in `nx.community.louvain_communities` (`fraudscope/graph.py` line 126). `python-louvain` is not imported anywhere in `fraudscope/` or `scripts/`.
2. **Python Version Mismatch & Uninstalled Local Environment:**
   - `runtime.txt` and `.github/workflows/ci.yml` target **Python 3.11**.
   - The local Windows environment is running **Python 3.12.10**, and none of the packages in `requirements.txt` or `requirements-dev.txt` (including `pytest`, `ruff`, `streamlit`, `torch`, `transformers`, `scikit-learn`) are currently installed in the active Python environment (`pytest` and `ruff` failed to resolve during inspection).
3. **Dependency Version Pins to Verify:**
   - `requirements-dev.txt` and `ci.yml` pin `scikit-learn==1.9.0` and `ruff==0.6.9`. Compatibility with Python 3.11 vs 3.12 and `torch==2.8.0` / `transformers==4.55.0` should be verified when setting up the virtual environment.

---

## 5. Recommended Modification Plan

I recommend executing improvements in **4 incremental phases**, preserving all working evaluation, audit, and UI infrastructure:

### Phase 1: Environment Setup & Quick Bug Fixes (Low Risk)
1. Create a Python 3.11 (or verified 3.12) virtual environment, install `requirements-dev.txt`, and run `ruff check .` + `pytest -q` to establish a green baseline.
2. Remove unused `python-louvain==0.16` from `requirements.txt`.
3. Fix the `pad_token` fallback (`if tok.pad_token is None: tok.pad_token = tok.eos_token`) and `dtype` kwarg in `scripts/generate_fakes.py`.
4. Guard empty DataFrames in `fraudscope/datasets.py::load_ring_reviews` with explicit column schema.
5. Deduplicate attack label mappings into `fraudscope/attacks.py` (or `config.py`) and optimize `_closest_gap_score` in `fraudscope/graph.py`.

### Phase 2: Data Regeneration & Generalizable Text Classifier
1. Build a reproducible `scripts/train_text.py` (replacing the legacy Kaggle notebook workflow) that:
   - Uses length-matched genuine reviews + multi-LLM fluent fakes (via `scripts/generate_fakes.py`) + human-written fakes (e.g., Ott et al. / Salminen et al. splits).
   - Enforces text-grouped splits (`GroupKFold` / group shuffle) and optional adversarial augmentation (`add_flaw_sentence`, `homoglyphs`) during training.
   - Increases `MAX_LENGTH` (e.g., `256` or `512`) and supports probability calibration (temperature scaling / Platt scaling) to fix the `96–97%` empty-mask bias.
2. Re-run `scripts/baselines.py`, `scripts/evaluate_text.py` (on `rings`, `ott`, `salminen`), and update `results/`.

### Phase 3: Unified Text + Behaviour Fusion & Unsupervised Ring Export
1. Re-run `scripts/build_graph.py` on the regenerated dataset (including `EVASION_TIER = 4` and `camouflage` rings) to produce:
   - An unbiased, label-free `detected_rings.json` (with `suspicion` scores and `A...` hex IDs).
   - `results/graph_eval_*.json` so Tab 3 renders live graph comparison metrics instead of the fallback prose.
2. Add a combined **Fusion / Ensemble** module (`fraudscope/fusion.py` or extension of `graph.py`) that combines per-review text score, reviewer-level graph features, and neighbour-aggregated features (adapting the `HistGradientBoostingClassifier` pattern from `scripts/benchmark_graph.py`), reporting **Text-only vs. Graph-only vs. Combined** metrics side by side.

### Phase 4: UI Enhancements (Batch & Live Graph Analysis)
1. Extend `app.py` / `fraudscope/ui/` (e.g., a new **"Analyze dataset"** tab or mode in Tab 2) allowing users to upload a CSV of reviews (`user_id`, `asin`, `timestamp`, `text`, `rating`) to run live batch text scoring, live reviewer-graph ring detection, and download flagged reviews/clusters.
2. Surface combined text + behaviour risk indicators in the cluster detail view (`rings_tab.py`).

---

**Awaiting your approval** before creating a virtual environment or making any code changes. Please let me know which phases or priorities you would like to proceed with.
