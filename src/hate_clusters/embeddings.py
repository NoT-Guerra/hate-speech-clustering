"""Tweet embeddings from pre-trained GloVe Twitter vectors.

GloVe Twitter (Pennington et al., 2014) was trained on 2B tweets, so it knows
slang, profanity and hashtags far better than general-purpose vectors. Each
tweet is the IDF-weighted mean of its word vectors, with the first principal
component removed (the "SIF" trick of Arora et al., 2017), which strips the
direction shared by all sentences and sharpens the clusters.
"""

from __future__ import annotations

import gzip
import urllib.request
from pathlib import Path

import numpy as np

GLOVE_URL = "https://github.com/RaRe-Technologies/gensim-data/releases/download/glove-twitter-100/glove-twitter-100.gz"
DEFAULT_GLOVE_PATH = Path("data/glove-twitter-100.gz")


def download_glove(path: Path = DEFAULT_GLOVE_PATH, url: str = GLOVE_URL) -> Path:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)  # noqa: S310 - fixed https URL
    return path


def load_vectors(path: Path, vocabulary: set[str]) -> dict[str, np.ndarray]:
    """Read only the vectors of words in ``vocabulary`` (keeps memory low)."""
    opener = gzip.open if str(path).endswith(".gz") else open
    vectors: dict[str, np.ndarray] = {}
    with opener(path, "rt", encoding="utf-8") as fh:
        first = fh.readline().split()
        if len(first) != 2:  # no header line, rewind to treat it as data
            fh.seek(0)
        for line in fh:
            word, _, rest = line.partition(" ")
            if word in vocabulary:
                vectors[word] = np.asarray(rest.split(), dtype=np.float32)
    return vectors


def embed(
    tokens: list[list[str]],
    vectors: dict[str, np.ndarray],
    idf: dict[str, float],
    remove_pc: bool = True,
) -> np.ndarray:
    """IDF-weighted average of word vectors, optionally minus the first PC."""
    dim = len(next(iter(vectors.values())))
    out = np.zeros((len(tokens), dim), dtype=np.float32)
    for i, toks in enumerate(tokens):
        known = [t for t in toks if t in vectors]
        if not known:
            continue
        weights = np.array([idf.get(t, 1.0) for t in known], dtype=np.float32)
        mat = np.stack([vectors[t] for t in known])
        out[i] = weights @ mat / weights.sum()
    if remove_pc:
        out = remove_first_component(out)
    norms = np.linalg.norm(out, axis=1, keepdims=True)
    return out / np.clip(norms, 1e-12, None)


def remove_first_component(x: np.ndarray) -> np.ndarray:
    centered = x - x.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pc = vt[0]
    return x - np.outer(x @ pc, pc)
