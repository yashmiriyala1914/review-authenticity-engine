# Audit & Verification Log

See [EXISTING_PROJECT_AUDIT.md](EXISTING_PROJECT_AUDIT.md) for the full initial codebase audit and 4-phase modification plan.

---

## Phase 1 Audit Verification (2026-12-11)

### Baseline Results (before Phase 1 edits)
- **Git Checkpoint:** `backup-pre-phase1` / `pre-phase1` created at commit `0beb586`.
- **Ruff (`ruff check .`):** `All checks passed!`
- **Pytest (`pytest -v`):** `25 passed in 17.22s` (Python `3.12.10`, `pytest 8.3.3`)

### Phase 1 Bug Fixes & Regression Tests

| Finding | Fix Applied | Regression Test |
| :--- | :--- | :--- |
| Unused `python-louvain==0.16` in `requirements.txt` | Removed `python-louvain==0.16`; verified only `nx.community.louvain_communities` is used | Existing `test_graph.py` suite |
| Missing `pad_token` fallback in `scripts/generate_fakes.py` | Added `configure_tokenizer(tok)` setting `padding_side="left"` and `pad_token=eos_token` if `None` | `test_generate_fakes_configure_tokenizer_sets_pad_token` |
| Empty `load_ring_reviews()` lacked columns in `fraudscope/datasets.py` | Passed explicit `columns=["text", "label", "tier", "user_id", "asin", "cluster_id"]` to `pd.DataFrame` | `test_load_ring_reviews_empty_preserves_schema` |
| Duplicated attack display labels in `score_tab.py` & `method_tab.py` | Added `ATTACK_LABELS` in `fraudscope/attacks.py` and imported it in both UI tabs | `test_attack_labels_match_registered_attacks` |
| $O(|a|\cdot|b|)$ loop in `fraudscope/graph.py::_closest_gap_score` | Replaced with $O(|a|+|b|)$ two-pointer scan on sorted timestamp arrays | `test_closest_gap_score_matches_bruteforce` |

### Post-Fix Results (after final Phase 1 edit)
- **Ruff (`ruff check .`):** `All checks passed!`
- **Pytest (`pytest -v`):** `29 passed in 2.95s`
