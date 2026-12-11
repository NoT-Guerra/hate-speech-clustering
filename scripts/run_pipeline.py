"""End-to-end run: download data, embed, cluster, interpret, plot.

Usage: python scripts/run_pipeline.py [--k K] [--out outputs]

Clustering runs in a 10-dimensional UMAP space built from the tweet embeddings
(the same recipe BERTopic uses): UMAP keeps the local neighbourhoods and makes
the distance-based clusterers far more effective than on raw 100-d vectors.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import umap

from hate_clusters import analysis, cluster, data, embeddings, features, plots
from hate_clusters.preprocess import clean_tweet


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=None, help="K-means clusters (default: best silhouette)")
    ap.add_argument("--k-min", type=int, default=4)
    ap.add_argument("--k-max", type=int, default=24)
    ap.add_argument("--min-tokens", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("outputs"))
    ap.add_argument(
        "--names",
        type=Path,
        default=Path("config/cluster_names.json"),
        help="human cluster labels; used only if k and seed match",
    )
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    # 1. data -----------------------------------------------------------------
    raw = data.load_raw(data.download())
    tweets = data.select_2022(raw)
    tweets["clean"] = tweets["text"].map(clean_tweet)
    tokens = features.tokenize(tweets["clean"])
    keep = np.array([len(t) >= args.min_tokens for t in tokens])
    tweets = tweets[keep].reset_index(drop=True)
    tokens = [t for t, k in zip(tokens, keep) if k]
    print(f"raw rows: {len(raw):,} | 2022 tweets kept: {len(tweets):,}")

    # 2. features ---------------------------------------------------------------
    vec, x_tfidf = features.tfidf(tweets["clean"])
    idf = dict(zip(vec.get_feature_names_out(), vec.idf_))
    vocab = {t for toks in tokens for t in toks}
    vectors = embeddings.load_vectors(embeddings.download_glove(), vocab)
    emb = embeddings.embed(tokens, vectors, idf)
    print(f"vocabulary covered by GloVe Twitter: {len(vectors):,}/{len(vocab):,}")

    # 3. clustering -------------------------------------------------------------
    reducer10 = umap.UMAP(n_components=10, n_neighbors=30, min_dist=0.0, metric="cosine", random_state=args.seed)
    emb10 = reducer10.fit_transform(emb)
    sel = cluster.select_k(emb10, range(args.k_min, args.k_max + 1, 2), seed=args.seed)
    k = args.k or sel.ks[int(np.argmax(sel.silhouette))]
    if k not in sel.ks:
        sel = cluster.select_k(emb10, sorted(set(sel.ks) | {k}), seed=args.seed)
    labels = cluster.kmeans(emb10, k, seed=args.seed)
    density = cluster.hdbscan(emb10, min_cluster_size=100)
    ari = cluster.agreement(labels, density)
    xy = umap.UMAP(n_components=2, n_neighbors=30, min_dist=0.1, metric="cosine", random_state=args.seed).fit_transform(
        emb
    )

    # 4. interpretation ---------------------------------------------------------
    terms = np.array(vec.get_feature_names_out())
    top = analysis.distinctive_terms(x_tfidf, labels, terms, n=10)
    theme = {c: analysis.assign_theme(t) for c, t in top.items()}
    names = {c: f"{c} {', '.join(t[:2])}" for c, t in top.items()}
    if args.names.exists():
        cfg = json.loads(args.names.read_text())
        if cfg.get("k") == k and cfg.get("seed") == args.seed:
            labels_cfg = {int(c): v for c, v in cfg["clusters"].items()}
            theme = {c: labels_cfg[c]["theme"] for c in top}
            names = {c: f"{c} · {labels_cfg[c]['name']}" for c in top}
    sizes = pd.Series(labels).value_counts()
    examples = {
        c: tweets.loc[labels == c, "text"].sample(5, random_state=args.seed).str.replace("\n", " ").tolist()
        for c in top
    }
    summary = pd.DataFrame(
        {
            "name": pd.Series(names),
            "size": sizes,
            "theme": pd.Series(theme),
            "top_terms": pd.Series(top),
        }
    ).sort_index()
    summary.index.name = "cluster"
    shares = analysis.target_shares(tweets["clean"], labels)

    # 5. outputs ----------------------------------------------------------------
    out = args.out
    flat = summary.assign(top_terms=summary["top_terms"].map(", ".join))
    flat.join((shares * 100).round(1).add_prefix("pct_")).to_csv(out / "cluster_summary.csv")
    tweets.assign(cluster=labels, hdbscan=density)[["clean", "cluster", "hdbscan"]].to_csv(
        out / "assignments.csv", index_label="row"
    )
    metrics = {
        "n_tweets": int(len(tweets)),
        "k": k,
        "k_selection": {"k": sel.ks, "silhouette": [round(s, 4) for s in sel.silhouette]},
        "hdbscan_clusters": int(density.max() + 1),
        "hdbscan_sizes": np.bincount(density[density >= 0]).tolist(),
        "hdbscan_noise_share": round(float((density == -1).mean()), 3),
        "ari_kmeans_vs_hdbscan": round(ari, 3),
        "examples": {int(c): e for c, e in examples.items()},
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False))

    order = summary.groupby("theme")["size"].sum().sort_values(ascending=False).index.tolist()
    colors = plots.theme_colors(order)
    plots.plot_k_selection(sel.ks, sel.silhouette, k, out / "k_selection.png")
    plots.plot_map(xy, labels, theme, colors, out / "cluster_map.png")
    plots.plot_sizes(summary, colors, out / "cluster_sizes.png")
    plots.plot_targets(shares, names, out / "target_groups.png")

    print(flat.to_string())
    print(json.dumps({k: v for k, v in metrics.items() if k != "examples"}, indent=2))


if __name__ == "__main__":
    main()
