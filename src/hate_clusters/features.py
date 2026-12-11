"""Text features: TF-IDF (for interpretation) and tokens (for embeddings)."""

from __future__ import annotations

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer


def tfidf(clean_text: pd.Series, min_df: int = 5, max_df: float = 0.5):
    vec = TfidfVectorizer(stop_words="english", min_df=min_df, max_df=max_df, sublinear_tf=True)
    return vec, vec.fit_transform(clean_text)


def tokenize(clean_text: pd.Series) -> list[list[str]]:
    return [[t for t in s.split() if t not in ENGLISH_STOP_WORDS and len(t) > 1] for s in clean_text]
