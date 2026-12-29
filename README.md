# Review Authenticity Engine

Detects potentially deceptive product reviews using two independent layers: a calibrated DistilBERT v2 text classifier for **individual reviews** and a behavioral reviewer graph for **coordinated reviewer groups**.

> **Important:** Suspicious groups are statistical coordination candidates, **not confirmed fraud**. This project operates strictly on user-provided authorized CSVs and research datasets—it **does not scrape Amazon, Flipkart, or other websites**.

---

## Key Features

- **Individual fake-review prediction (`Score a review`):** Scores a single review with calibrated DistilBERT v2 (`max_length=256`, temperature scaling), displays a three-band verdict (`<= 35%` genuine, `35–65%` uncertain, `>= 65%` likely synthetic), computes optional SHAP word attributions, and stress-tests predictions against 6 meaning-preserving edits.
- **Product-level CSV analysis (`Product analysis`):** Upload an authorized CSV (up to 5 MB / 2,000 rows), filter by product or analyze all products, configure threshold / NLP weight / optional embeddings, inspect stale-settings warnings, search predictions, and download filtered individual CSVs and full group CSVs.
- **Behavioral graph-based reviewer-group detection:** Links reviewers who review the same products using timing proximity (`exp(-gap / 1 day)`), Jaccard product overlap, and optional `all-MiniLM-L6-v2` mean text-embedding cosine similarity; runs Louvain community detection and ranks clusters by `density * mean_weight + nlp_weight * mean_fake_probability`.
- **Coordinated Clusters dashboard (`Coordinated clusters`):** Switches cleanly between:
  - **Live Analysis:** Reads the latest uploaded CSV results from Product analysis, showing interactive scatter plot, selectable cluster table, bipartite reviewer–product graph, and linked review predictions.
  - **Research Benchmark:** Preserves the static historical v1 export (`detected_rings.json`) with its original filters, risk bands, and caveats.
- **Historical research & audit (`Method and results`):** Documents the historical v1 self-audit (shortcut checks, perturbation robustness, Ott et al. OOD failure, and real YelpChi/Amazon graph benchmarks) clearly separated from the deployed v2 model.

---

## System Architecture & Data Flow

```text
Authorized CSV Upload (<= 5 MB, <= 2,000 rows)
  │
  ▼
fraudscope/ui/product_tab.py::prepare_uploaded_csv()  [cached by raw bytes]
  └─► fraudscope/pipeline.py::prepare_application_frame()
        ├─ normalize_column_names()  (case/space/hyphen-insensitive alias rename)
        ├─ strip/drop empty text, normalize user_id & asin, parse UTC timestamps
        └─ enforce MAX_CSV_ROWS
  │
  ▼
fraudscope/pipeline.py::analyze_application_csv()
  ├─ Layer 1: classify_reviews()
  │    ├─ deduplicates identical texts in first-seen order
  │    ├─ runs calibrated DistilBERT v2 (shared @st.cache_resource runtime)
  │    └─ maps p_fake back to every original row -> predicted_label
  │
  ├─ Layer 2: detect_reviewer_groups()
  │    ├─ checks MAX_GRAPH_USERS before optional MiniLM embeddings
  │    ├─ optional: build_application_user_embeddings() [lru_cache(maxsize=1), deduped]
  │    ├─ build_reviewer_graph() [enforces MAX_GRAPH_USERS / PAIRS / EDGES]
  │    ├─ detect_communities() (NetworkX Louvain)
  │    └─ score_clusters() (unsupervised suspicion + optional nlp_weight)
  │
  ▼
st.session_state["product_analysis_result"]  (9 safe columns, no ground-truth fields)
  ├─ Product analysis tab (metrics, searchable table, expanders, CSV downloads)
  └─ Coordinated clusters tab (Live Analysis mode)
```

### How the Three Signals Differ

| Signal | Scope | What It Measures | Affects Individual `p_fake`? |
| :--- | :--- | :--- | :--- |
| **DistilBERT v2 NLP score** | Single review | Text-level fake probability using calibrated `distilbert-base-uncased` (no cross-review context). | **Yes** (produces `p_fake` & `predicted_label`) |
| **Behavioral graph suspicion** | Group of accounts | Coordination via timing proximity (`0.4`), Jaccard product overlap (`0.3`), and optional text similarity (`0.3`). | **No** (independent layer) |
| **Optional MiniLM embeddings** | Graph edges | Cosine similarity between reviewers' mean `all-MiniLM-L6-v2` embeddings on shared products. | **No** (graph edges only) |

Because NLP and graph layers are independent, a review predicted as **genuine** by DistilBERT can still belong to a **suspicious** reviewer group if the accounts exhibit unusual temporal or product-overlap coordination.

---

## Technology Stack

- **UI:** `streamlit==1.49.0`, Altair (via Streamlit), `matplotlib==3.10.6` (transitive for `pandas.Styler`)
- **NLP / Embeddings / XAI:** `torch==2.8.0+cpu`, `transformers==4.55.0`, `sentence-transformers==5.1.0`, `shap==0.48.0`
- **Data & Graph:** `pandas==2.3.1`, `numpy==2.3.2`, `networkx==3.5` (built-in Louvain)
- **Evaluation / Testing / Linting (`requirements-dev.txt`):** `scikit-learn==1.9.0`, `scipy>=1.13`, `pytest==8.3.3`, `ruff==0.6.9`
- **Target Python:** `3.11` (`runtime.txt`, `.github/workflows/ci.yml`)

---

## Verified v2 Model Information

From `fraudscope/config.py` and `models/distilbert_v2/training_summary.json`:

- **Hugging Face model ID:** [`yaswanthmiriyala/review-authenticity-engine-v2`](https://huggingface.co/yaswanthmiriyala/review-authenticity-engine-v2)
- **Pinned revision (`HF_MODEL_REVISION`):** `1614ca4cae7b5d1ccda94fba96237b4bed1f4ed7`
- **Base model:** `distilbert-base-uncased`
- **Max sequence length (`MAX_LENGTH`):** `256` tokens
- **Epochs:** `3`
- **Calibration:** Validation temperature scaling (`temperature = 1.6255`)
- **Training datasets:** Length-matched Salminen et al. and Ott et al. splits (`train_raw = 2,040`, `train_augmented = 2,346`, `val = 680`, `test_salminen = 373`, `test_ott = 307`)
- **Local override:** Set `MODEL_PATH` to a local model directory (e.g. `models/distilbert_v2`). Note that `models/distilbert_v2/model.safetensors` is tracked via Git LFS.

### Verified v2 Held-Out Metrics (`models/distilbert_v2/training_summary.json`)

| Split | `n` | ROC-AUC | PR-AUC | F1 | Precision | Recall | ECE |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation (`val`) | 680 | 0.9579 | 0.9582 | 0.8792 | 0.8161 | 0.9529 | 0.0742 |
| Salminen et al. test | 373 | 0.9782 | 0.9792 | 0.9372 | 0.9040 | 0.9728 | 0.0691 |
| Ott et al. test | 307 | 0.9244 | 0.9188 | 0.8439 | 0.7684 | 0.9359 | 0.0988 |

---

## Installation & Running Locally

### Windows (PowerShell)

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements-dev.txt
streamlit run app.py
```

### Linux / macOS (Python 3.11)

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```

`requirements.txt` uses `--extra-index-url https://download.pytorch.org/whl/cpu` and `torch==2.8.0+cpu` so Linux x86_64 installs avoid multi-GB CUDA wheels.

### Optional Environment Variables

- `MODEL_PATH`: Local model directory or alternate Hugging Face model ID (defaults to `yaswanthmiriyala/review-authenticity-engine-v2`).
- `HF_MODEL_REVISION`: Override pinned Hugging Face commit revision (defaults to `1614ca4cae7b5d1ccda94fba96237b4bed1f4ed7`).

To run offline with a local copy of the model:

```powershell
$env:MODEL_PATH="models/distilbert_v2"
$env:HF_HUB_OFFLINE="1"
$env:TRANSFORMERS_OFFLINE="1"
.\.venv\Scripts\streamlit.exe run app.py
```

---

## Using the Four Tabs

1. **Score a review:** Paste a review or pick an example, click **Score review**, view the calibrated probability and three-band verdict, inspect optional SHAP token attributions, and run the 6-edit stress test.
2. **Product analysis:** Upload an authorized CSV, preview normalized rows, choose all products or a single product, adjust threshold / NLP contribution / optional MiniLM embeddings, click **Run product analysis**, filter results, and download CSVs. A warning banner appears if you change settings after a run without re-running.
3. **Coordinated clusters:** Use the **Data source** selector to inspect **Live Analysis** (from the latest Product analysis run) or **Research Benchmark** (static `detected_rings.json` historical v1 synthetic export).
4. **Method and results:** Review the **historical v1** audit findings (shortcut checks, perturbation drops, Ott et al. OOD failure) and real fraud-graph benchmarks (`YelpChi`, `Amazon`). Those historical v1 charts were **not** generated by v2.

---

## CSV Schema

Column names are matched case-insensitively with spaces and hyphens treated as underscores (`Review-Text` → `review_text` → `text`). Extra non-alias columns (such as `review_id`) are accepted during upload and excluded from `individual_predictions`. If a CSV contains two different columns mapping to the same canonical field, validation rejects it.

| Field | Required? | Supported Aliases |
| :--- | :--- | :--- |
| Review text (`text`) | **Yes** | `text`, `review`, `review_text`, `content` |
| Reviewer ID (`user_id`) | Optional (needed for graph) | `user_id`, `reviewer_id`, `customer_id` |
| Product ID (`asin`) | Optional (needed for graph & product filter) | `asin`, `product_id`, `product` |
| Timestamp (`timestamp`) | Optional (needed for graph) | `timestamp`, `review_date`, `date` |
| Rating (`rating`) | Optional | `rating`, `stars`, `score` |

---

## Upload & Graph-Processing Limits

Configured in `fraudscope/config.py`, `.streamlit/config.toml`, and `fraudscope/ui/product_tab.py`:

| Limit | Value | Purpose |
| :--- | :--- | :--- |
| `server.maxUploadSize` / `MAX_UPLOAD_BYTES` | `5 MB` | Rejects oversized uploads before parsing |
| `MAX_CSV_ROWS` | `2,000` | Caps CPU inference time and session memory |
| `MAX_GRAPH_USERS` | `2,000` | Checked before optional embeddings and pair generation |
| `MAX_GRAPH_CANDIDATE_PAIRS` | `50,000` | Enforced incrementally during pair generation |
| `MAX_GRAPH_EDGES` | `25,000` | Enforced before adding edges to `nx.Graph` |
| `MAX_GROUP_EXPANDERS` | `50` | Limits rendered detail expanders (full list stays in table & CSV) |
| `max_product_reviewers` (default) | `60` | Skips high-degree products that connect everyone |
| `edge_threshold` / cluster size | `0.15` / `4–30` | Graph edge filter and Louvain cluster size bounds |

---

## Historical v1 Benchmarks (`results/`)

The JSON files under `results/` (`baselines_rings.json`, `text_eval_rings.json`, `text_eval_ott.json`, `graph_benchmark_amazon.json`, `graph_benchmark_yelpchi.json`) and `detected_rings.json` preserve the **historical v1** research audit and CARE-GNN graph benchmarks. They are shown in **Method and results** and **Research Benchmark** mode for transparency.

- Real fraud-graph benchmark (CARE-GNN, 40/60 stratified splits, 3 seeds):
  - **YelpChi** (45,954 reviews): PR-AUC `0.797` (node only) → `0.879` (node + neighbours); Recall@1% FPR `48.0%` → `62.9%`.
  - **Amazon** (8,639 users): PR-AUC `0.899` (node only) → `0.928` (node + neighbours); Recall@1% FPR `80.9%` → `83.8%`.

---

## Deployment Notes

- **Entry point:** `streamlit run app.py`
- **Dependencies:** `requirements.txt` (includes `--extra-index-url https://download.pytorch.org/whl/cpu` and `torch==2.8.0+cpu`; wheel size `175.53 MB` on Linux x86_64 Python 3.11)
- **Python version:** `runtime.txt` specifies `python-3.11`
- **Recommended resources:** **1–2 vCPU, 2 GB RAM** (DistilBERT v2 measured `~610–625 MB` warm RSS locally; optional `all-MiniLM-L6-v2` adds an estimated `~150–250 MB` RAM when enabled). On ~1 GB RAM tiers such as Streamlit Community Cloud, keep `use_embeddings` off by default.
- **CI:** `.github/workflows/ci.yml` runs `ruff check .` and `pytest -q` on Python 3.11 with `streamlit==1.49.0`, `torch==2.8.0+cpu`, and `sentence-transformers==5.1.0`.

---

## Verification

```powershell
.\.venv\Scripts\ruff.exe check .
.\.venv\Scripts\pytest.exe -q
```

---

## Limitations & Future Work

- Suspicious reviewer groups reflect statistical coordination, not verified fraud.
- Uploaded review text lives in active Streamlit session memory until replaced or cleared.
- Live cluster graphs show bipartite reviewer–product links from `individual_predictions`; weighted reviewer–reviewer edges (`timing`, `text`, `overlap`) are not stored in session state.
- `st.altair_chart` still uses `use_container_width=True` because `streamlit==1.49.0` does not support `width` on `st.altair_chart`.
- Local `models/distilbert_v2/model.safetensors` requires Git LFS if falling back offline on a fresh clone.
- CSV decoding supports UTF-8 and UTF-8 with BOM (`utf-8-sig`), with strict Windows-1252 (`cp1252`) fallback when UTF-8 decoding fails; if decoding still fails, the app displays a clear error asking the user to resave the CSV as UTF-8.

See also: [STATUS.md](STATUS.md), [MODEL_CARD.md](MODEL_CARD.md), [AUDIT.md](AUDIT.md), [EXISTING_PROJECT_AUDIT.md](EXISTING_PROJECT_AUDIT.md). Licence: MIT.
