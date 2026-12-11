import numpy as np

from scripts.compare_thresholds import select_validation_thresholds


def test_threshold_selection_uses_validation_scores_only():
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])

    thresholds = select_validation_thresholds(y, scores)

    assert thresholds["0.50"] == 0.5
    assert set(thresholds) == {
        "0.50",
        "validation_fpr_0.1",
        "validation_fpr_0.05",
        "validation_fpr_0.01",
        "validation_best_f1",
    }
    assert 0.0 <= thresholds["validation_best_f1"] <= 1.0
