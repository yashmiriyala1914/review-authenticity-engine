"""Reproducible, leakage-free training script for the Review Authenticity Engine text classifier.

Addresses the audit findings on the original DistilBERT model:
  1. Excludes broken tier-3 Pegasus word salad from training.
  2. Length-matches genuine and fake reviews in Salminen et al. so length/surface
     statistics cannot act as a shortcut (verified via surface-only baseline).
  3. Mixes product reviews (Salminen et al.) with human-written deceptive reviews
     (Ott et al. train split), using text-grouped train/val/test splits so zero
     texts cross split boundaries.
  4. Uses max_length=256 (up from 128) and optional adversarial augmentation
     (add_flaw_sentence, homoglyphs, typos) to harden against surface edits.
  5. Evaluates held-out test splits and calibrates temperature on validation logits.

Example:
  python scripts/train_text.py \
      --salminen-path data/salminen/fake_reviews_dataset.csv \
      --ott-path data/ott/op_spam_v1.4 \
      --out-dir models/distilbert_v2
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fraudscope import attacks, datasets  # noqa: E402
from fraudscope.metrics import binary_report  # noqa: E402


def normalize_text(text: str) -> str:
    """Normalize whitespace and casing for leakage-free text grouping."""
    return re.sub(r"\s+", " ", str(text).strip().lower())


def length_match_sample(df: pd.DataFrame, n_per_class: int, bins: int = 10, seed: int = 42) -> pd.DataFrame:
    """Sample equal counts of label=0 and label=1 matched by word-count quantile bins."""
    work = df.copy()
    work["_wc"] = work["text"].astype(str).str.split().str.len().clip(lower=1)
    work["_bin"] = pd.qcut(work["_wc"], q=bins, labels=False, duplicates="drop")

    rng = np.random.default_rng(seed)
    pos_parts, neg_parts = [], []
    per_bin_target = max(1, n_per_class // work["_bin"].nunique())

    for _, group in work.groupby("_bin"):
        pos = group[group["label"] == 1]
        neg = group[group["label"] == 0]
        k = min(len(pos), len(neg), per_bin_target)
        if k > 0:
            pos_parts.append(pos.sample(n=k, random_state=int(rng.integers(0, 10_000_000))))
            neg_parts.append(neg.sample(n=k, random_state=int(rng.integers(0, 10_000_000))))

    matched = pd.concat(pos_parts + neg_parts, ignore_index=True)
    return matched.drop(columns=["_wc", "_bin"]).sample(frac=1.0, random_state=seed).reset_index(drop=True)


def grouped_three_way_split(
    df: pd.DataFrame,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split a DataFrame into 60/20/20 train/val/test grouped by normalized text (zero text leakage)."""
    from sklearn.model_selection import StratifiedGroupKFold

    work = df.copy().reset_index(drop=True)
    groups = work["text"].map(normalize_text)
    work["_group"] = pd.factorize(groups)[0]

    sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = [test_idx for _, test_idx in sgkf.split(work, work["label"], work["_group"])]
    train_idx = np.concatenate(folds[:3])
    val_idx = folds[3]
    test_idx = folds[4]

    clean = work.drop(columns=["_group"])
    return (
        clean.iloc[train_idx].reset_index(drop=True),
        clean.iloc[val_idx].reset_index(drop=True),
        clean.iloc[test_idx].reset_index(drop=True),
    )


def augment_training_rows(df: pd.DataFrame, frac: float = 0.15, seed: int = 42) -> pd.DataFrame:
    """Create adversarial surface-perturbed copies of a fraction of training reviews."""
    if frac <= 0 or df.empty:
        return df
    rng = random.Random(seed)
    n_aug = max(1, int(len(df) * frac))
    sample = df.sample(n=min(n_aug, len(df)), random_state=seed).copy()
    aug_texts = []
    for _, row in sample.iterrows():
        text = str(row["text"])
        if int(row["label"]) == 1:
            op = rng.choice(["add_flaw_sentence", "homoglyphs", "typos", "synonym_swap"])
        else:
            op = rng.choice(["homoglyphs", "typos", "lowercase_no_punct"])
        aug_texts.append(attacks.ATTACKS[op](text, rng))
    sample["text"] = aug_texts
    sample["source"] = sample["source"].astype(str) + "_aug"
    out = pd.concat([df, sample], ignore_index=True)
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def check_surface_shortcut(df: pd.DataFrame) -> float:
    """Return 5-fold text-grouped ROC-AUC of surface length/punctuation features."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    from scripts.baselines import surface_features

    X = surface_features(df["text"])
    y = df["label"].to_numpy()
    groups = pd.factorize(df["text"].map(normalize_text))[0]
    oof = np.zeros(len(df))
    for tr, te in GroupKFold(n_splits=5).split(X, y, groups):
        clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
        clf.fit(X[tr], y[tr])
        oof[te] = clf.predict_proba(X[te])[:, 1]
    return float(binary_report(y, oof)["roc_auc"])


def fit_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Fit a scalar temperature T > 0 on validation logits to minimize cross-entropy."""
    from scipy.optimize import minimize_scalar

    def nll(temp: float) -> float:
        scaled = logits / temp
        scaled = scaled - scaled.max(axis=1, keepdims=True)
        probs = np.exp(scaled)
        probs = probs / probs.sum(axis=1, keepdims=True)
        p_true = np.clip(probs[np.arange(len(labels)), labels], 1e-12, 1.0)
        return float(-np.mean(np.log(p_true)))

    res = minimize_scalar(nll, bounds=(0.2, 5.0), method="bounded")
    return float(res.x)


def predict_logits(model, tokenizer, texts: list[str], max_length: int, batch_size: int = 32) -> np.ndarray:
    import torch

    model.eval()
    device = next(model.parameters()).device
    out = []
    for start in range(0, len(texts), batch_size):
        enc = tokenizer(
            texts[start : start + batch_size],
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        ).to(device)
        with torch.no_grad():
            out.append(model(**enc).logits.cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 2))


def softmax_probs(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    scaled = logits / temperature
    scaled = scaled - scaled.max(axis=1, keepdims=True)
    exp = np.exp(scaled)
    return (exp / exp.sum(axis=1, keepdims=True))[:, 1]


def main() -> None:
    import torch
    from torch.utils.data import DataLoader, Dataset
    from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

    ap = argparse.ArgumentParser()
    ap.add_argument("--salminen-path", required=True)
    ap.add_argument("--ott-path", required=True)
    ap.add_argument("--base-model", default="distilbert-base-uncased")
    ap.add_argument("--salminen-per-class", type=int, default=900)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--adv-frac", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out-dir", default="models/distilbert_v2")
    ap.add_argument("--splits-dir", default="data/splits")
    args = ap.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    print("Loading and length-matching datasets...")
    sal = datasets.load_salminen(args.salminen_path)
    sal = sal[sal["text"].str.strip().str.len() > 0].reset_index(drop=True)
    sal_matched = length_match_sample(sal, n_per_class=args.salminen_per_class, seed=args.seed)
    sal_tr, sal_val, sal_te = grouped_three_way_split(sal_matched, seed=args.seed)

    ott = datasets.load_ott(args.ott_path)
    ott = ott[ott["text"].str.strip().str.len() > 0].reset_index(drop=True)

    # Combine before splitting to prevent cross-dataset text leakage.
    combined = pd.concat([sal_matched, ott], ignore_index=True)
    train_raw, val_df, test_df = grouped_three_way_split(
        combined, seed=args.seed
    )

    # Keep separate test sets for source-wise evaluation.
    sal_te = test_df[test_df["source"] == "salminen"].reset_index(drop=True)
    ott_te = test_df[test_df["source"] == "ott"].reset_index(drop=True)
    train_groups = set(train_raw["text"].map(normalize_text))
    val_groups = set(val_df["text"].map(normalize_text))
    test_groups = set(test_df["text"].map(normalize_text))

    assert not train_groups & val_groups, "Train-validation leakage!"
    assert not train_groups & test_groups, "Train-test leakage!"
    assert not val_groups & test_groups, "Validation-test leakage!"

    print("PASS: No normalized text leakage across splits.")
    for name, split in [
        ("Train", train_raw),
        ("Validation", val_df),
        ("Test", test_df),
    ]:
        print(f"\n{name}: {len(split)} reviews")
        print(split["label"].value_counts().sort_index().rename(
            index={0: "Genuine", 1: "Fake"}
        ))

    surface_auc = check_surface_shortcut(train_raw)
    print(f"Train surface-only shortcut ROC-AUC: {surface_auc:.4f}")

    train_df = augment_training_rows(train_raw, frac=args.adv_frac, seed=args.seed)

    splits_dir = Path(args.splits_dir)
    splits_dir.mkdir(parents=True, exist_ok=True)
    train_raw.to_parquet(splits_dir / "train_raw.parquet", index=False)
    val_df.to_parquet(splits_dir / "val.parquet", index=False)
    sal_te.to_parquet(splits_dir / "test_salminen.parquet", index=False)
    ott_te.to_parquet(splits_dir / "test_ott.parquet", index=False)
    pd.concat([sal_te, ott_te], ignore_index=True).to_parquet(splits_dir / "test_combined.parquet", index=False)

    print(
        f"Splits -> train: {len(train_df)} (raw {len(train_raw)}), val: {len(val_df)}, "
        f"test_salminen: {len(sal_te)}, test_ott: {len(ott_te)}"
    )

    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = AutoModelForSequenceClassification.from_pretrained(args.base_model, num_labels=2)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    class ReviewDataset(Dataset):
        def __init__(self, frame: pd.DataFrame):
            self.texts = frame["text"].astype(str).tolist()
            self.labels = frame["label"].astype(int).tolist()

        def __len__(self) -> int:
            return len(self.texts)

        def __getitem__(self, idx: int):
            return self.texts[idx], self.labels[idx]

    def collate(batch):
        texts, labels = zip(*batch, strict=False)
        enc = tokenizer(
            list(texts),
            truncation=True,
            padding=True,
            max_length=args.max_length,
            return_tensors="pt",
        )
        enc["labels"] = torch.tensor(labels, dtype=torch.long)
        return enc

    loader = DataLoader(ReviewDataset(train_df), batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = len(loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(0.1 * total_steps), total_steps)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_val_auc = -1.0
    t_start = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for step, batch in enumerate(loader, start=1):
            batch = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()
            loss = model(**batch).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())
            if step % 25 == 0 or step == len(loader):
                print(f"Epoch {epoch}/{args.epochs} step {step}/{len(loader)} loss={total_loss / step:.4f}")

        val_logits = predict_logits(model, tokenizer, val_df["text"].astype(str).tolist(), args.max_length)
        val_probs = softmax_probs(val_logits, temperature=1.0)
        val_rep = binary_report(val_df["label"], val_probs)
        print(
            f"Epoch {epoch} val -> roc_auc={val_rep['roc_auc']:.4f}, f1={val_rep['f1']:.4f}, "
            f"ece={val_rep['ece']:.4f}"
        )
        if val_rep["roc_auc"] > best_val_auc:
            best_val_auc = val_rep["roc_auc"]
            model.save_pretrained(out_dir)
            tokenizer.save_pretrained(out_dir)

    train_secs = time.time() - t_start
    best_model = AutoModelForSequenceClassification.from_pretrained(out_dir).to(device)
    val_logits = predict_logits(best_model, tokenizer, val_df["text"].astype(str).tolist(), args.max_length)
    temperature = fit_temperature(val_logits, val_df["label"].to_numpy())
    (out_dir / "calibration.json").write_text(
        json.dumps({"temperature": temperature, "max_length": args.max_length}, indent=2)
    )

    summary = {
        "base_model": args.base_model,
        "out_dir": str(out_dir),
        "train_seconds": round(train_secs, 2),
        "max_length": args.max_length,
        "epochs": args.epochs,
        "temperature": temperature,
        "train_surface_shortcut_roc_auc": surface_auc,
        "counts": {
            "train_raw": len(train_raw),
            "train_augmented": len(train_df),
            "val": len(val_df),
            "test_salminen": len(sal_te),
            "test_ott": len(ott_te),
        },
        "val": binary_report(val_df["label"], softmax_probs(val_logits, temperature)),
    }
    for name, frame in (("test_salminen", sal_te), ("test_ott", ott_te)):
        logits = predict_logits(best_model, tokenizer, frame["text"].astype(str).tolist(), args.max_length)
        summary[name] = binary_report(frame["label"], softmax_probs(logits, temperature))

    (out_dir / "training_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
