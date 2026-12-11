"""Static figures for the README (matplotlib, light theme)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

# Categorical palette in fixed order, one hue per theme (never cycled).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
OTHER_COLOR = "#9c9c9c"
TEXT = "#1f1f1f"
TEXT_2 = "#5c5c5c"
GRID = "#e6e6e6"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"]
)

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": TEXT_2,
        "xtick.color": TEXT_2,
        "ytick.color": TEXT_2,
        "axes.titlecolor": TEXT,
        "axes.titleweight": "bold",
        "axes.spines.top": False,
        "axes.spines.right": False,
    }
)


def theme_colors(themes: list[str]) -> dict[str, str]:
    """Fixed-order colours: largest theme first; 'Other' is always grey."""
    named = [t for t in themes if t != "Other"][: len(PALETTE)]
    colors = {t: PALETTE[i] for i, t in enumerate(named)}
    colors["Other"] = OTHER_COLOR
    return colors


def plot_k_selection(ks, silhouette, chosen_k, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    ax.plot(ks, silhouette, color=PALETTE[0], lw=2, marker="o", ms=6)
    i = ks.index(chosen_k)
    ax.scatter([chosen_k], [silhouette[i]], s=90, color=PALETTE[0], edgecolor="white", lw=2, zorder=3)
    ax.annotate(
        f"k = {chosen_k} (used)",
        (chosen_k, silhouette[i]),
        xytext=(10, 4),
        textcoords="offset points",
        color=TEXT,
        va="bottom",
    )
    ax.set_xticks(ks)
    ax.margins(y=0.15)
    ax.set_xlabel("number of clusters k")
    ax.set_ylabel("silhouette score")
    ax.set_title("Choosing k: K-means silhouette in UMAP space", loc="left")
    ax.grid(axis="y", color=GRID)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_map(
    xy: np.ndarray, labels: np.ndarray, cluster_theme: dict[int, str], colors: dict[str, str], path: Path
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    themes = [cluster_theme[int(c)] for c in labels]
    for theme, color in colors.items():
        m = np.array([t == theme for t in themes])
        if m.any():
            ax.scatter(xy[m, 0], xy[m, 1], s=3, alpha=0.35, color=color, lw=0, label=theme, rasterized=True)
    lo, hi = np.percentile(xy, [0.5, 99.5], axis=0)
    pad = 0.05 * (hi - lo)
    ax.set_xlim(lo[0] - pad[0], hi[0] + pad[0])
    ax.set_ylim(lo[1] - pad[1], hi[1] + pad[1])
    for c in np.unique(labels):
        cx, cy = np.median(xy[labels == c], axis=0)
        if not (lo[0] <= cx <= hi[0] and lo[1] <= cy <= hi[1]):
            continue  # tiny far-away bot clusters: listed in the size chart instead
        ax.text(
            cx,
            cy,
            str(c),
            ha="center",
            va="center",
            fontsize=9,
            color=TEXT,
            weight="bold",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec=GRID, alpha=0.9),
        )
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.set_title("Tweets collected in 2022, UMAP projection (numbers = K-means clusters)", loc="left")
    leg = ax.legend(markerscale=5, frameon=False, loc="upper left", bbox_to_anchor=(1.0, 1.0))
    for h in leg.legend_handles:
        h.set_alpha(1)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_sizes(summary: pd.DataFrame, colors: dict[str, str], path: Path) -> None:
    s = summary.sort_values("size")
    fig, ax = plt.subplots(figsize=(10, 0.62 * len(s) + 1.2))
    ylabels = [f"{n}\n{', '.join(t[:5])}" for n, t in zip(s["name"], s["top_terms"])]
    ax.barh(range(len(s)), s["size"], color=[colors[t] for t in s["theme"]], height=0.7, edgecolor="white", lw=2)
    ax.set_yticks(range(len(s)), ylabels, fontsize=8.5)
    for i, v in enumerate(s["size"]):
        ax.text(v + 15, i, f"{v:,}", va="center", color=TEXT_2, fontsize=9)
    ax.set_xlabel("tweets")
    ax.set_title("Cluster sizes and their most distinctive words", loc="left")
    ax.grid(axis="x", color=GRID)
    handles = [plt.Rectangle((0, 0), 1, 1, color=colors[t]) for t in colors if t in set(s["theme"])]
    ax.legend(handles, [t for t in colors if t in set(s["theme"])], frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_targets(shares: pd.DataFrame, cluster_names: dict[int, str], path: Path) -> None:
    data = shares.T * 100
    fig, ax = plt.subplots(figsize=(10, 3.8))
    im = ax.imshow(data.values, cmap=BLUES, aspect="auto", vmin=0, vmax=max(1.0, float(data.values.max())))
    ax.set_xticks(range(data.shape[1]), [cluster_names[int(c)] for c in data.columns], rotation=45, ha="right")
    ax.set_yticks(range(data.shape[0]), data.index)
    for (i, j), v in np.ndenumerate(data.values):
        if v >= 1:
            ax.text(
                j,
                i,
                f"{v:.0f}",
                ha="center",
                va="center",
                fontsize=8,
                color="white" if v > 0.55 * data.values.max() else TEXT,
            )
    for side in ax.spines.values():
        side.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("% of tweets in the cluster")
    cb.outline.set_visible(False)
    ax.set_title("Which groups does each cluster mention? (% of tweets, keyword match)", loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
