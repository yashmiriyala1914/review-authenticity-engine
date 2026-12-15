"""Build the reviewer graph, rank clusters without labels, evaluate against labels, export rings.

Input: a labelled parquet/CSV with columns user_id, asin, timestamp, text, label (1 = planted), tier.
The original training run's file is fraudscope_full_labeled_v2.parquet.

  python scripts/build_graph.py --input data/fraudscope_full_labeled_v2.parquet
  python scripts/build_graph.py --input data/full.parquet --no-text --ablate
  python scripts/build_graph.py --demo        # toy data with planted, evasive and camouflaged rings

What it reports (results/graph_eval_<name>.json):
  * ranking quality of the unsupervised suspicion score: precision@k clusters
  * reviewer-level precision / recall when flagging the top clusters
  * baselines: same-product-within-48h rule and FRAUDAR dense blocks
  * optional ablation: drop each edge signal (timing / text / overlap) in turn
  * recall per tier, including the evasion tier the text model cannot see
Exported rings are the top clusters by suspicion score, not filtered by labels.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fraudscope import graph as gr  # noqa: E402
from fraudscope import synthetic as syn  # noqa: E402
from fraudscope.config import RESULTS_DIR, RINGS_PATH  # noqa: E402


def load_input(args) -> tuple[pd.DataFrame, str]:
    if args.demo:
        real = syn.make_toy_reviews(n_users=600, n_products=200, seed=args.seed)
        configs = (
            [syn.RingConfig(tier=1, n_reviewers=10) for _ in range(6)]
            + [syn.RingConfig(tier=2, n_reviewers=12) for _ in range(6)]
            + [syn.RingConfig(tier=syn.EVASION_TIER, n_reviewers=12) for _ in range(6)]
            + [syn.RingConfig(tier=syn.EVASION_TIER, n_reviewers=12, camouflage_per_member=2) for _ in range(6)]
        )
        return syn.plant_rings(real, configs, seed=args.seed), "demo"
    path = Path(args.input)
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)
    return df, path.stem


def user_embeddings(df: pd.DataFrame, model_name: str) -> dict:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(model_name)
    emb = model.encode(df["text"].astype(str).tolist(), batch_size=128, show_progress_bar=True)
    frame = pd.DataFrame({"user_id": df["user_id"].to_numpy(), "i": np.arange(len(df))})
    return {u: emb[idx["i"].to_numpy()].mean(axis=0) for u, idx in frame.groupby("user_id")}


def run(df, embeddings, weights, args, nlp_weight_override: float | None = None) -> dict:
    is_fake = df.groupby("user_id")["label"].max().astype(bool).to_dict()
    user_tier = df.groupby("user_id")["tier"].max().to_dict()
    user_products = df.groupby("user_id")["asin"].apply(set).to_dict()

    g = gr.build_reviewer_graph(df, embeddings, weights=weights, edge_threshold=args.edge_threshold)
    communities = gr.detect_communities(g, seed=args.seed)
    user_fake_probs = None
    user_fake_shares = None
    if "p_fake" in df.columns:
        user_fake_probs, user_fake_shares = gr.reviewer_fake_probabilities(df, "p_fake")
    clusters = gr.score_clusters(
        g,
        communities,
        user_products,
        args.min_size,
        args.max_size,
        user_fake_probabilities=user_fake_probs,
        user_fake_probability_shares=user_fake_shares,
        nlp_weight=args.nlp_weight if nlp_weight_override is None else nlp_weight_override,
    )

    top = clusters[: args.top_k]
    flagged = {u for c in top for u in c.users}
    tiers = sorted(t for t in df["tier"].unique() if t != 0)
    recall_by_tier = {}
    for t in tiers:
        members = {u for u, tt in user_tier.items() if tt == t}
        recall_by_tier[str(t)] = len(flagged & members) / len(members) if members else None

    return {
        "graph": {"nodes": g.number_of_nodes(), "edges": g.number_of_edges(), "communities": len(communities),
                  "candidate_clusters": len(clusters)},
        "precision_at_k": gr.precision_at_k(clusters, is_fake),
        f"flag_top_{args.top_k}": gr.evaluate_flagged(flagged, is_fake),
        "recall_by_tier": recall_by_tier,
        "_clusters": clusters,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input")
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--no-text", action="store_true", help="skip sentence embeddings (behaviour only)")
    ap.add_argument(
        "--nlp-model",
        default=None,
        help="optional local or Hugging Face model ID for per-review probabilities",
    )
    ap.add_argument(
        "--allow-default-calibration",
        action="store_true",
        help="legacy opt-in; use default temperature 1.0 and max_length 256",
    )
    ap.add_argument(
        "--nlp-weight",
        type=float,
        default=0.0,
        help="optional cluster ranking weight for mean fake probability",
    )
    ap.add_argument("--embedder", default="all-MiniLM-L6-v2")
    ap.add_argument("--ablate", action="store_true")
    ap.add_argument("--edge-threshold", type=float, default=0.15)
    ap.add_argument("--min-size", type=int, default=4)
    ap.add_argument("--max-size", type=int, default=30)
    ap.add_argument("--top-k", type=int, default=150)
    ap.add_argument("--fraudar-blocks", type=int, default=20)
    ap.add_argument("--export", type=int, default=150, help="clusters to export to detected_rings.json (0 = none)")
    ap.add_argument("--export-path", default=str(RINGS_PATH))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not args.demo and not args.input:
        ap.error("--input or --demo is required")

    df, name = load_input(args)
    df = df.dropna(subset=["user_id", "asin", "timestamp"]).reset_index(drop=True)
    nlp_inference_status = "not_requested"
    nlp_model = args.nlp_model
    if args.nlp_model:
        from fraudscope.model import score_fake_probabilities
        df["p_fake"] = score_fake_probabilities(
            df["text"].astype(str).tolist(),
            args.nlp_model,
            allow_default_calibration=args.allow_default_calibration,
        )
        nlp_inference_status = "executed"
    elif "p_fake" in df.columns:
        nlp_inference_status = "existing_column"
    is_fake = df.groupby("user_id")["label"].max().astype(bool).to_dict()
    embeddings = None if (args.no_text or args.demo) else user_embeddings(df, args.embedder)

    result = {"input": name, "reviews": int(len(df)), "reviewers": len(is_fake),
              "planted_reviewers": int(sum(is_fake.values())), "text_signal": embeddings is not None}

    main_run = run(df, embeddings, gr.EdgeWeights(), args)
    clusters = main_run.pop("_clusters")
    result["louvain"] = main_run

    p_fake_values = (
        pd.to_numeric(df["p_fake"], errors="coerce").where(
            lambda s: np.isfinite(s)
        ) if "p_fake" in df.columns else pd.Series(dtype=float)
    )
    result["nlp"] = {
        "inference_status": nlp_inference_status,
        "model": nlp_model,
        "weight": float(args.nlp_weight),
        "reviews_scored": int(p_fake_values.notna().sum()),
        "mean_fake_probability": (
            float(p_fake_values.mean()) if p_fake_values.notna().any() else None
        ),
    }

    graph_only_run = run(df, embeddings, gr.EdgeWeights(), args, nlp_weight_override=0.0)
    graph_only_clusters = graph_only_run.pop("_clusters")
    combined_clusters = clusters
    graph_only_ranking = [c.cluster_id for c in graph_only_clusters]
    combined_ranking = [c.cluster_id for c in combined_clusters]
    result["nlp"]["graph_only_cluster_scores"] = [
        {
            "cluster_id": int(c.cluster_id),
            "graph_suspicion": round(c.graph_suspicion, 8),
        }
        for c in graph_only_clusters[: args.top_k]
    ]
    result["nlp"]["combined_cluster_scores"] = [
        {
            "cluster_id": int(c.cluster_id),
            "graph_suspicion": round(c.graph_suspicion, 8),
            "mean_fake_probability": (
                round(c.mean_fake_probability, 8) if c.mean_fake_probability is not None else None
            ),
            "nlp_contribution": round(c.nlp_contribution, 8),
            "combined_suspicion": round(c.suspicion, 8),
        }
        for c in combined_clusters[: args.top_k]
    ]
    result["nlp"]["cluster_ranking_changed"] = graph_only_ranking != combined_ranking

    window = gr.coreview_window_baseline(df, window_hours=48)
    result["baseline_48h_window"] = gr.evaluate_flagged({u for c in window for u in c}, is_fake)

    edges = set(zip(df["user_id"], df["asin"], strict=False))
    blocks = gr.fraudar(edges, n_blocks=args.fraudar_blocks)
    result["baseline_fraudar"] = gr.evaluate_flagged({u for b in blocks for u in b["users"]}, is_fake)

    if args.ablate:
        result["ablation"] = {}
        for signal in ("timing", "text", "overlap"):
            if signal == "text" and embeddings is None:
                continue
            r = run(df, embeddings, gr.EdgeWeights().without(signal), args)
            r.pop("_clusters")
            result["ablation"][f"without_{signal}"] = r

    # Demo numbers come from toy data and are only a smoke test, so keep them out of results/.
    out = (RESULTS_DIR / "demo" if args.demo else RESULTS_DIR) / f"graph_eval_{name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2, default=float))
    print(json.dumps(result, indent=2, default=float))
    print(f"wrote {out}")

    if args.export and not args.demo:
        export = []
        for c in clusters[: args.export]:
            members = set(c.users)
            reviews = df[df["user_id"].isin(members)]
            export.append({
                "cluster_id": int(c.cluster_id),
                "size": len(c.users),
                "suspicion": round(c.suspicion, 4),
                "mean_fake_probability": (
                    round(c.mean_fake_probability, 6) if c.mean_fake_probability is not None else None
                ),
                "fake_ratio": float(np.mean([is_fake[u] for u in c.users])),
                "reviews": reviews[
                    [col for col in ("user_id", "asin", "text", "tier", "rating", "p_fake") if col in reviews.columns]
                ].head(40).to_dict("records"),
            })
        Path(args.export_path).write_text(json.dumps(export, indent=2, default=str), encoding="utf-8")
        print(f"exported {len(export)} clusters to {args.export_path}")


if __name__ == "__main__":
    main()
