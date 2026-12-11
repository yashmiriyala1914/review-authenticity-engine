# Project Status

**Last Updated:** 2026-12-11  
**Current Phase:** Phase 1 Complete (Awaiting Approval for Phase 2)  
**Git Checkpoint:** Branch `backup-pre-phase1`, Tag `pre-phase1`

---

## Phase Progress

| Phase | Scope | Status |
| :--- | :--- | :--- |
| **Phase 0** | Repository audit (`EXISTING_PROJECT_AUDIT.md`) | Done |
| **Phase 1** | Environment setup, bug fixes, regression tests | Done |
| **Phase 2** | Data regeneration & generalizable text classifier | Pending approval |
| **Phase 3** | Unified text + behaviour fusion & unsupervised ring export | Pending approval |
| **Phase 4** | UI enhancements (batch CSV & live graph analysis) | Pending approval |

---

## Environment & Verification

- **Virtual Environment:** `.venv` created using local Python `3.12.10` (`C:\Users\yaswa\AppData\Local\Programs\Python\Python312\python.exe`; Python 3.11 is not installed locally, while `runtime.txt` and CI target Python 3.11).
- **Dependencies:** `requirements-dev.txt` installed cleanly into `.venv`.
- **Baseline (pre-fix):** `ruff check .` passed (`All checks passed!`), `pytest -v` passed (`25 passed in 17.22s`).
- **Post-Phase 1:** `ruff check .` passed (`All checks passed!`), `pytest -v` passed (`29 passed in 2.95s`).

## Phase 1 Changes

1. Removed unused `python-louvain==0.16` from `requirements.txt` (graph clustering uses `nx.community.louvain_communities`).
2. Added `configure_tokenizer()` in `scripts/generate_fakes.py` to set `padding_side = "left"` and fall back `pad_token = eos_token` when `pad_token is None`.
3. Guarded empty DataFrame schema in `fraudscope/datasets.py::load_ring_reviews`.
4. Centralized attack display labels into `fraudscope/attacks.py::ATTACK_LABELS` and reused them in `fraudscope/ui/score_tab.py` and `fraudscope/ui/method_tab.py`.
5. Optimized `fraudscope/graph.py::_closest_gap_score` from $O(|a| \cdot |b|)$ to an $O(|a| + |b|)$ two-pointer scan over sorted timestamp arrays.
6. Added 4 regression tests across `tests/test_attacks_and_model.py`, `tests/test_graph.py`, and `tests/test_rings.py`.
