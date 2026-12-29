---
language: en
license: mit
base_model: distilbert-base-uncased
tags: [text-classification, fake-review-detection]
---

# Model Card: review-authenticity-engine (v2)

This model card documents the **deployed DistilBERT v2** model used by the Review Authenticity Engine application. Earlier v1 research results are preserved at the end in a clearly separated [Historical v1 Model](#historical-v1-model-superseded) section.

---

## 1. Model Overview and Intended Use

- **Model type:** Binary sequence classifier (`distilbert-base-uncased`) classifying individual product reviews as genuine (`0`) or fake/synthetic (`1`).
- **Intended use:** Research, academic evaluation, and portfolio demonstration of fake-review detection, serving as one independent signal alongside behavioral reviewer-graph analysis.
- **Out-of-scope use:** Not suitable for automated moderation of real marketplace reviews, account suspension, legal enforcement, or making consequential decisions about real customers.
- **Data sourcing:** The application accepts user-provided authorized CSV files and research datasets. It does not scrape Amazon, Flipkart, or other websites.

---

## 2. Model Identifiers and Revision

Verified from `fraudscope/config.py`:

| Field | Value |
| --- | --- |
| **Hugging Face model ID** | [`yaswanthmiriyala/review-authenticity-engine-v2`](https://huggingface.co/yaswanthmiriyala/review-authenticity-engine-v2) |
| **Pinned revision (`HF_MODEL_REVISION`)** | `1614ca4cae7b5d1ccda94fba96237b4bed1f4ed7` |
| **Base model** | `distilbert-base-uncased` |
| **Local fallback path (`LOCAL_MODEL_ID`)** | `models/distilbert_v2` (`model.safetensors` tracked via Git LFS) |
| **Environment overrides** | `MODEL_PATH` (default: `HF_MODEL_ID`), `HF_MODEL_REVISION` |

---

## 3. Training Datasets and Split Sizes

Verified from `models/distilbert_v2/training_summary.json` and `README.md`:

The v2 model was trained and evaluated on length-matched **Salminen et al.** and **Ott et al.** splits:

| Split | Row Count (`n`) | Positives (Fake) | Notes |
| --- | ---: | ---: | --- |
| `train_raw` | 2,040 | *Not recorded* | Pre-augmentation training split |
| `train_augmented` | 2,346 | *Not recorded* | Augmented training split used for fine-tuning |
| `val` | 680 | 340 | Balanced validation split (used for temperature scaling) |
| `test_salminen` | 373 | 184 | Held-out Salminen et al. test split |
| `test_ott` | 307 | 156 | Held-out Ott et al. test split |

*Unrecorded details:* `training_summary.json` does not record the exact per-dataset share inside `train_raw`/`train_augmented` or the specific augmentation method used to grow `train_raw` (2,040) to `train_augmented` (2,346).

---

## 4. Training Configuration

Verified from `models/distilbert_v2/training_summary.json`:

| Parameter | Value |
| --- | --- |
| **Base model** | `distilbert-base-uncased` |
| **Maximum sequence length (`max_length`)** | `256` tokens |
| **Epochs** | `3` |
| **Training duration (`train_seconds`)** | `2295.04` s (~38.3 min) |
| **Surface-shortcut baseline (`train_surface_shortcut_roc_auc`)** | `0.7524` (`0.7523865820838139`) |

*Unrecorded details:* Optimizer, learning rate, batch size, random seed, mixed-precision setting, and training hardware are not recorded in `models/distilbert_v2/training_summary.json`.

---

## 5. Calibration

Verified from `models/distilbert_v2/calibration.json`, `models/distilbert_v2/training_summary.json`, and `fraudscope/model.py`:

- **Method:** Validation temperature scaling applied before softmax (`logits / temperature`).
- **Exact temperature:** `1.6255133685583374`
- **Maximum sequence length in `calibration.json`:** `256`
- **Runtime validation:** `fraudscope/model.py::validate_calibration()` requires `temperature` to be finite and strictly greater than `0`, and `max_length` to be a positive integer.
- **Default calibration policy:** `allow_default_calibration` defaults to `False`; the production bundle loader fails rather than silently substituting an uncalibrated temperature (`1.0`).

---

## 6. Evaluation Methodology and Metrics (v2)

All metrics below are taken verbatim from `models/distilbert_v2/training_summary.json` and rounded to 4 decimal places for readability (exact floats appear in the JSON file):

| Metric | `val` (`n=680`) | `test_salminen` (`n=373`) | `test_ott` (`n=307`) |
| --- | ---: | ---: | ---: |
| **Positives** | 340 | 184 | 156 |
| **Accuracy** | 0.8691 | 0.9357 | 0.8241 |
| **Precision** | 0.8161 | 0.9040 | 0.7684 |
| **Recall** | 0.9529 | 0.9728 | 0.9359 |
| **F1** | 0.8792 | 0.9372 | 0.8439 |
| **False Positive Rate (FPR)** | 0.2147 | 0.1005 | 0.2914 |
| **ROC-AUC** | 0.9579 | 0.9782 | 0.9244 |
| **PR-AUC** | 0.9582 | 0.9792 | 0.9188 |
| **Recall @ 1% FPR** | 0.5853 | 0.6522 | 0.2051 |
| **Threshold @ 1% FPR** | 0.9324 | 0.9318 | 0.9404 |
| **ECE** | 0.0742 | 0.0691 | 0.0988 |
| **Brier score** | 0.0970 | 0.0599 | 0.1304 |

**Interpretation notes:**

- While ROC-AUC is strong across all three splits (`0.9244`–`0.9782`), FPR at the default operating point is substantial on `test_ott` (`0.2914`), and **Recall @ 1% FPR** drops to `0.2051` on `test_ott`.
- `train_surface_shortcut_roc_auc = 0.7524` indicates that surface-level cues are reduced compared to the historical v1 synthetic data (`0.96`), but are **not** completely eliminated.

---

## 7. Individual Review Scoring Behavior

Verified from `fraudscope/model.py`, `fraudscope/pipeline.py`, and `fraudscope/config.py`:

- **Inference:** `make_predict_fn()` tokenizes texts with truncation and padding to `max_length=256`, runs CPU/PyTorch batched inference (`batch_size=32`, `torch.no_grad()`), divides logits by `temperature`, and applies `softmax` to return `[p_genuine, p_fake]`.
- **Batch deduplication:** `classify_reviews()` deduplicates identical review texts in first-seen order before calling the model, then maps `p_fake` back to every original row while preserving order, reviewer IDs, product IDs, and metadata.
- **CSV / Product Analysis classification:** Uses a configurable `threshold` (default `0.5` in `classify_reviews()`) to assign `predicted_label` (`"fake"` if `p_fake >= threshold`, else `"genuine"`).
- **Single-review tab verdict bands (`verdict_for()`):**
  - `p_fake <= 0.35` (`UNCERTAIN_LOW`): `"genuine"` (*Likely genuine*)
  - `0.35 < p_fake < 0.65`: `"uncertain"` (*Uncertain: needs human review*)
  - `p_fake >= 0.65` (`UNCERTAIN_HIGH`): `"fake"` (*Likely synthetic*)

---

## 8. NLP Prediction vs. Graph-Based Coordination Detection

Verified from `fraudscope/pipeline.py` and `fraudscope/graph.py`:

The application uses **two independent layers**:

| Layer | Function / Module | Scope | What It Measures | Modifies Individual `p_fake`? |
| --- | --- | --- | --- | --- |
| **Layer 1: DistilBERT v2 NLP** | `classify_reviews()` (`fraudscope/pipeline.py`) | Single review | Text-level fake probability from `distilbert-base-uncased` with no cross-review context. | **Yes** (produces `p_fake`, `p_genuine`, `predicted_label`) |
| **Layer 2: Behavioral reviewer graph** | `build_reviewer_graph()`, `detect_communities()`, `score_clusters()` (`fraudscope/graph.py`) | Reviewer groups | Coordination signals between reviewers sharing products: timing proximity (`0.4`), Jaccard product overlap (`0.3`), and optional text cosine similarity (`0.3`). | **No** (independent layer) |

- **Default graph parameters:** `edge_threshold=0.15`, `max_product_reviewers=60`, Louvain cluster size `4–30`, timing score `exp(-min_gap / 1 day)`.
- **Cluster suspicion score:** `density * mean_weight + nlp_weight * mean_fake_probability` (default `nlp_weight=0.3` in `detect_reviewer_groups()`).
- **Independent verdicts:** A review classified as `"genuine"` by DistilBERT v2 can still appear inside a suspicious reviewer group if its account shows strong timing proximity or product-overlap coordination with other accounts.
- **Candidate groups only:** Suspicious clusters represent statistical coordination patterns for human review, **not confirmed fraud**.

---

## 9. Optional MiniLM Text Embeddings

Verified from `fraudscope/pipeline.py`:

- **Model:** `all-MiniLM-L6-v2` (via `sentence_transformers.SentenceTransformer`), disabled by default (`use_embeddings=False`).
- **Lazy loading and caching:** Loaded lazily inside `_get_sentence_transformer()` with `@lru_cache(maxsize=1)`.
- **Deduplication and weighting:** `build_application_user_embeddings()` encodes unique review texts in first-seen order (`batch_size=128`, `show_progress_bar=False`) and maps vectors back to every review row before averaging per reviewer, preserving per-review weighting for duplicate texts.
- **Scope:** Reviewer embeddings affect **only** the `text` cosine similarity component (`weights.text=0.3`) of graph edges in Layer 2. They do **not** modify individual DistilBERT predictions or `p_fake`.
- **Fallback:** If embedding generation fails or returns empty output, `detect_reviewer_groups()` falls back to a behavior-only graph and attaches an `embedding_warning`.

---

## 10. Model Loading, Caching, and Local Fallback

Verified from `fraudscope/model.py` and `fraudscope/ui/model_runtime.py`:

- **Bundle loading (`load_model_bundle()`):**
  - If `MODEL_ID` (from `MODEL_PATH`, defaulting to `HF_MODEL_ID`) points to an existing local directory, tokenizer, weights, and `calibration.json` load strictly with `local_files_only=True` (`model_source="local"`, `calibration_source="local"`).
  - Otherwise, tokenizer, weights, and `calibration.json` are fetched from Hugging Face at pinned `HF_MODEL_REVISION` (`model_source="hosted"`, `calibration_source="hosted"`).
  - If loading the default `HF_MODEL_ID` or its hosted `calibration.json` fails, the loader falls back to `LOCAL_MODEL_ID` (`models/distilbert_v2`) with `local_files_only=True` (`model_source="local_fallback"`, `calibration_source="local"`).
  - Non-default remote model IDs raise `RuntimeError` rather than silently falling back.
- **Streamlit runtime caching (`get_model_runtime()`):**
  - Caches a single `ModelRuntime` via `@st.cache_resource(show_spinner=False)`.
  - The cache key incorporates `model_id`, `revision`, and fingerprints of `config.json`, `calibration.json`, and `tokenizer.json` (SHA-256) plus `model.safetensors` (`size:mtime_ns`). For remote model IDs, the local fallback directory fingerprint is also included so local replacements invalidate the cache.

---

## 11. Limitations, Risks, and Ethical Considerations

- **Does not detect all fake reviews:** Text classifiers miss fluent, context-dependent, or out-of-distribution deceptive reviews and cannot verify real-world purchase authenticity.
- **False positives affect real customers:** On `test_ott`, FPR is `29.14%` (and Recall @ 1% FPR is `20.51%`). Treating a high score as proof of dishonesty risks falsely accusing genuine reviewers.
- **Dataset and domain limits:** Evaluated only on balanced `val`, `test_salminen`, and `test_ott` splits. Performance on other product categories, non-English reviews, short informal reviews, or evolving LLM-generated reviews is not established here.
- **Base-rate calibration:** Temperature scaling improves probability calibration on the balanced validation split (`340` positives out of `680`), not on any real-world marketplace base rate of fake reviews.
- **Surface cues remain:** `train_surface_shortcut_roc_auc = 0.7524` means style/length artifacts can still influence predictions.
- **Responsible interpretation:** Always combine individual scores and coordination signals with human judgment and independent evidence. Do not label suspicious graph clusters as confirmed fraud.

---

## Historical v1 Model (Superseded)

> **Note:** The information below describes the **historical v1** model from earlier research in this repository. It is **not** the model deployed in the current application, and these metrics must **not** be mixed with v2 results above.

- **Architecture & training:** `distilbert-base-uncased` fine-tuned for binary classification (`0` = genuine, `1` = synthetic), max length `128` tokens, `3` epochs, learning rate `2e-5`, batch size `32`, `fp16`, trained on Kaggle with two T4 GPUs.
- **Training data:** Amazon Electronics reviews from the McAuley Lab 2023 release (genuine class) plus synthetic fakes planted in rings across 400 products:
  - Tier 1 (Template): fixed opener, noun, and closer phrases.
  - Tier 2 (Combinatorial): templated sentences with sampled adjectives and reasons.
  - Tier 3 (Paraphrased): Pegasus paraphrases of genuine review sentences.
- **Known v1 data problem:** An audit found tier-3 paraphrases were mostly degenerate (word loops and fragments such as `"group way3 playingre balance well"`).
- **Historical v1 evaluation & audit findings:**
  - Held-out synthetic split recall: `100%` (tier 1), `100%` (tier 2), `99.3%` (tier 3), `100%` genuine kept genuine.
  - Surface-feature logistic regression (length, punctuation, casing alone) reached `0.96` ROC-AUC on the same kind of data.
  - With every word masked, v1 still output `0.96–0.97` fake probability.
  - Appending one ordinary complaint sentence dropped planted-fake recall from `99.9%` to `43.6%`; Cyrillic look-alike substitution dropped it to `67%`.
  - **Out-of-distribution (Ott et al. deceptive hotel corpus, 1,600 reviews):** v1 flagged none of the reviews; ROC-AUC `0.59`, Recall @ 1% FPR `3%`.
  - Full historical v1 evaluation artifacts remain in `results/` (produced by `scripts/evaluate_text.py`) and `detected_rings.json`.

See also: [README.md](README.md), [STATUS.md](STATUS.md), [AUDIT.md](AUDIT.md). License: MIT.
