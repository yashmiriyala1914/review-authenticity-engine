# Project Status

**Last Updated:** 2026-12-29  
**Current Stage:** Stage 6 (Pre-Deployment Readiness) — Step 3 Complete  
**Deployment Status:** Not yet deployed with Stage 1–6 changes (working tree changes are uncommitted)

---

## Completed Features

- **Phase 1 — Foundation & Bug Fixes:** Virtual environment setup, removed unused `python-louvain`, fixed `pad_token` fallback in `scripts/generate_fakes.py`, guarded empty `load_ring_reviews()` schema, centralized `ATTACK_LABELS`, optimized `_closest_gap_score` two-pointer scan.
- **Stage 1–4 — Hardening & Performance:**
  - Centralized CSV/graph limits (`MAX_UPLOAD_BYTES = 5 MB`, `MAX_CSV_ROWS = 2,000`, `MAX_GRAPH_USERS = 2,000`, `MAX_GRAPH_CANDIDATE_PAIRS = 50,000`, `MAX_GRAPH_EDGES = 25,000`, `MAX_GROUP_EXPANDERS = 50`).
  - `server.maxUploadSize = 5` in `.streamlit/config.toml`.
  - Identifier normalization & missing/whitespace-only exclusion in `pipeline.py` and `graph.py`.
  - Lazy `@lru_cache(maxsize=1)` caching for optional `SentenceTransformer`.
  - Unique-text deduplication in both `classify_reviews()` and `build_application_user_embeddings()`.
  - Safe 9-column projection for `individual_predictions` (excluding extra and ground-truth columns).
  - Cached uploaded CSV byte parsing (`prepare_uploaded_csv`), cached group CSV bytes (`group_csv_bytes`), skipped empty CSV serialization, and uploader-reset session-state cleanup.
  - Skipped redundant UTC `pd.to_datetime` conversion and replaced per-cluster `isin()` scans with `value_counts()` in `detect_reviewer_groups()`.
  - Configured CPU-only PyTorch (`--extra-index-url https://download.pytorch.org/whl/cpu`, `torch==2.8.0+cpu`) in `requirements.txt`.
- **Stage 5 — Live Integration & UI Accuracy:**
  - Connected `rings_tab.py` (**Live Analysis**) to `st.session_state["product_analysis_result"]` while keeping **Research Benchmark** (`detected_rings.json`) unchanged.
  - Fixed duplicate canonical column bug in `normalize_column_names()` (rename instead of copy).
  - Standardized pluralization (`pluralize()`) and human-readable table labels without altering CSV export headers.
  - Updated `MODEL_URL` and tab documentation to identify the deployed **v2** model accurately and label **v1** outputs as historical.
  - Added clarifying notes distinguishing individual NLP scores, behavioral graph suspicion, and edge-only optional MiniLM embeddings.
  - Added stale-settings warning indicator in `product_tab.py`.
  - Replaced `use_container_width` with `width="stretch"` / `width="content"` on `st.dataframe` and `st.button` (`streamlit==1.49.0`).
- **Stage 6 — CI & Lint Fixes:**
  - Updated `.github/workflows/ci.yml` to include `streamlit==1.49.0`, `torch==2.8.0+cpu`, and `sentence-transformers==5.1.0` (CPU-only, skipping `shap`/`matplotlib`).
  - Fixed Ruff `UP038` lint error in `fraudscope/rings.py:77`.

---

## Current Architecture

- **Text Model (v2):** `yaswanthmiriyala/review-authenticity-engine-v2` (pinned revision `1614ca4cae7b5d1ccda94fba96237b4bed1f4ed7`), `distilbert-base-uncased`, `max_length=256`, validation temperature scaling (`temperature=1.6255`), trained on length-matched Salminen et al. + Ott et al. splits.
- **Graph Layer:** NetworkX Louvain community detection over reviewer-to-reviewer edges weighted by timing proximity (`0.4`), Jaccard product overlap (`0.3`), and optional MiniLM text-embedding cosine similarity (`0.3`). Unsupervised suspicion = `density * mean_weight + nlp_weight * mean_fake_probability`.
- **UI:** 4-tab Streamlit app (`Score a review`, `Product analysis`, `Coordinated clusters`, `Method and results`).

---

## Verification Status

- **Ruff (`ruff check .`):** `All checks passed!`
- **Pytest (`pytest -q`):** `208 passed`
- **Offline startup (`AppTest.from_file('app.py')`):** `exceptions: 0, errors: 0`
- **Local benchmark (DistilBERT v2, CPU, behavior-only graph):**
  - 500 reviews: `4.31 s` warm (`618.5 MB` RSS)
  - 1,000 reviews: `6.61 s` warm (`609.9 MB` RSS)
  - 2,000 reviews: `12.94 s` warm (`624.5 MB` RSS)
  - Cold model load: `5.84 s` (`88.8 MB` → `388.7 MB` RSS)

---

## Known Limitations

- Suspicious reviewer groups indicate coordination patterns, not confirmed fraud.
- Live cluster view draws a bipartite reviewer–product graph rather than weighted reviewer–reviewer edges.
- `st.altair_chart` retains `use_container_width=True` (`width` is unsupported in `streamlit==1.49.0`).
- Local `models/distilbert_v2/model.safetensors` uses Git LFS; clean clones without LFS must fetch from Hugging Face Hub.
- CSV uploads support UTF-8 and UTF-8 with BOM (`utf-8-sig`), with strict Windows-1252 (`cp1252`) fallback; unsupported encodings fail with a message asking the user to resave the CSV as UTF-8.

---

## Remaining Tasks

- Commit, push, and verify GitHub Actions CI passes on Python 3.11.
- Deploy to target host (recommended: 1–2 vCPU / 2 GB RAM; budget: Streamlit Community Cloud ~1 GB RAM with `use_embeddings=False`).
- Update `APP_URL` in `.github/workflows/keep-awake.yml` if deploying to a new URL.
- **UI/UX redesign** (still pending, planned after deployment readiness).
