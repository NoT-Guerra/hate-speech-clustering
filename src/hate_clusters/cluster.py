"""Clustering models and model-selection helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


@dataclass
class KSelection:
    ks: list[int]
    silhouette: list[float]
    inertia: list[float]


def select_k(x: np.ndarray, ks: range, seed: int = 0, sample_size: int = 5000) -> KSelection:
    """Fit KMeans for each k and record silhouette (cosine on unit vectors) and inertia."""
    sil, inertia = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
        sil.append(float(silhouette_score(x, km.labels_, sample_size=sample_size, random_state=seed)))
        inertia.append(float(km.inertia_))
    return KSelection(list(ks), sil, inertia)


def kmeans(x: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    return KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(x)


def hdbscan(x: np.ndarray, min_cluster_size: int = 80, min_samples: int = 10) -> np.ndarray:
    """Density-based clustering; label -1 marks noise (tweets in no dense region)."""
    return HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples).fit_predict(x)


def agreement(a: np.ndarray, b: np.ndarray, ignore_noise: bool = True) -> float:
    """Adjusted Rand index between two labelings, optionally skipping HDBSCAN noise."""
    mask = (b != -1) if ignore_noise else np.ones_like(b, dtype=bool)
    return float(adjusted_rand_score(a[mask], b[mask]))
