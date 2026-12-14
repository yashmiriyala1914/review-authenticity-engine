# Project Status

**Last Updated:** 2026-12-11  
**Current Phase:** Phase 2 Complete

## Phase Progress

| Phase | Scope | Status |
|---|---|---|
| Phase 0 | Repository audit | Complete |
| Phase 1 | Environment setup, bug fixes, regression tests | Complete |
| Phase 2 | Dataset preparation, classifier training, evaluation | Complete |
| Phase 3 | Unified text + behavioural fusion and unsupervised fraud-ring detection | Pending |
| Phase 4 | Batch CSV analysis and live graph analysis UI | Pending |

## Phase 2 Achievements

1. Combined Salminen and Ott review datasets.
2. Implemented normalized-text leakage prevention across splits.
3. Trained DistilBERT classifier for 3 epochs.
4. Saved model at `models/distilbert_v2`.
5. Added old-versus-new model comparison.
6. Added validation-only threshold experiments.
7. Added regression tests for model and threshold comparisons.

## Model Performance

| Dataset | Accuracy | F1 | ROC-AUC | FPR |
|---|---:|---:|---:|---:|
| Salminen | 93.57% | 93.72% | 97.82% | 10.05% |
| Ott | 82.41% | 84.39% | 92.44% | 29.14% |

Experimental threshold `0.8716` reduces Ott FPR to 13.25%, with an Ott F1 of 85.71%.

## Verification

- Latest test suite: 31 passed.
- Git working tree: Clean.
- Model weights: Saved and preserved.
- Git checkpoint: `982bb64`.

## Next Phase

Phase 3: Integrate review-text predictions with reviewer behaviour and coordinated fraud-ring detection.

Do not remove or replace existing working features.