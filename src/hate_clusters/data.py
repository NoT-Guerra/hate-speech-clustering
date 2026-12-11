"""Download and select the 2022-collected portion of the dataset."""

from __future__ import annotations

import re
import urllib.request
from pathlib import Path

import pandas as pd

DATA_URL = "https://raw.githubusercontent.com/AH-98/Hate-Speech-Dataset/main/Hate%20Speech%20Dataset%20-%202022.csv"
DEFAULT_PATH = Path("data/hate_speech_2022.csv")

# Markers of the older Waseem & Hovy (2016) tweets that the upstream file
# re-uses in its first half: retweet prefixes, old t.co links and the
# "My Kitchen Rules" TV show hashtag that dominates that corpus.
LEGACY_PATTERN = re.compile(r"RT @|http://t\.co|#mkr", re.IGNORECASE)


def download(path: Path = DEFAULT_PATH, url: str = DATA_URL) -> Path:
    """Download the raw CSV once and return its local path."""
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)  # noqa: S310 - fixed https URL
    return path


def load_raw(path: Path = DEFAULT_PATH) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.rename(columns={"Text": "text", "Final label": "label"})
    return df[["text", "label"]].dropna(subset=["text"]).reset_index(drop=True)


def find_2022_start(df: pd.DataFrame, window: int = 500, threshold: float = 0.02) -> int:
    """Index where the 2022 collection starts.

    The file is an ordered concatenation: legacy tweets first, then the tweets
    collected in 2022. The start is the first row after which a rolling window
    contains (almost) no legacy markers.
    """
    legacy = df["text"].str.contains(LEGACY_PATTERN).astype(float).reset_index(drop=True)
    # forward-looking rolling share of legacy rows
    rolling = legacy[::-1].rolling(window, min_periods=window).mean()[::-1].fillna(0.0)
    # first index from which every forward window stays below the threshold
    clean_after = rolling.gt(threshold)[::-1].cumsum()[::-1] == 0
    start = int(clean_after.idxmax()) if clean_after.any() else len(df)
    if start > len(df) - window:
        raise ValueError("could not locate the 2022 portion of the file")
    return start


def select_2022(df: pd.DataFrame) -> pd.DataFrame:
    """Return only tweets collected in 2022, without legacy rows or duplicates."""
    start = find_2022_start(df)
    out = df.iloc[start:]
    out = out[~out["text"].str.contains(LEGACY_PATTERN)]
    out = out.drop_duplicates(subset="text")
    return out.reset_index(drop=True)
