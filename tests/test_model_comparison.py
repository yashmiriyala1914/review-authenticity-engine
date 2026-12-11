from scripts.compare_models import METRIC_COLUMNS, comparison_table


def test_comparison_table_has_one_row_per_dataset_and_model():
    salminen = {
        "old": {"n": 373, "accuracy": 0.1, "precision": 0.2, "recall": 0.3, "f1": 0.4,
                 "roc_auc": 0.5, "pr_auc": 0.6, "fpr": 0.7, "brier": 0.8},
        "new": {"n": 373, "accuracy": 0.9, "precision": 0.8, "recall": 0.7, "f1": 0.6,
                 "roc_auc": 0.5, "pr_auc": 0.4, "fpr": 0.3, "brier": 0.2},
    }
    ott = {
        "old": dict(salminen["old"], n=307),
        "new": dict(salminen["new"], n=307),
    }

    rows = comparison_table(salminen, ott)

    assert len(rows) == 4
    assert {(row["dataset"], row["model"]) for row in rows} == {
        ("Salminen", "old"),
        ("Salminen", "new"),
        ("Ott", "old"),
        ("Ott", "new"),
    }
    assert all(set(METRIC_COLUMNS) <= set(row) for row in rows)
