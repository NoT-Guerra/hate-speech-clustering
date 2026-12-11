"""Cluster interpretation: distinctive terms, themes and targeted groups."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from scipy import sparse

# Seed lexicons used to give each cluster a coarse, human-readable theme.
# A cluster gets the theme whose seed words overlap most with its top terms.
THEMES: dict[str, set[str]] = {
    "Sexual content & spam": {
        "porn",
        "nsfw",
        "horny",
        "cum",
        "cock",
        "pussy",
        "tits",
        "milf",
        "anal",
        "onlyfans",
        "nudes",
        "dm",
        "webcam",
        "slut",
        "sex",
        "sexy",
        "livesex",
        "phonesex",
        "videos",
        "clips",
        "fuckfriend",
        "doggiestyle",
    },
    "Slurs & insults": {
        "bitch",
        "bitches",
        "hoes",
        "nigga",
        "niggas",
        "whore",
        "dumbbitch",
        "fuckingbitch",
        "dickhead",
        "shitdick",
        "stupid",
        "idiot",
        "dumbfuck",
        "dickweed",
        "asswipe",
        "motherfuck",
        "hate",
        "fucck",
    },
    "Politics & society": {
        "trump",
        "biden",
        "abortion",
        "court",
        "rape",
        "rapist",
        "assault",
        "abuse",
        "state",
        "america",
        "women",
        "men",
        "protestant",
        "police",
        "government",
        "democrats",
        "republicans",
        "sexual",
        "heterosexual",
    },
    "Entertainment & media": {
        "movie",
        "song",
        "album",
        "music",
        "game",
        "play",
        "show",
        "beavis",
        "butthead",
        "jackass",
        "team",
        "season",
        "episode",
        "playboy",
        "paradise",
    },
    "Daily life & body humour": {
        "day",
        "night",
        "tonight",
        "today",
        "work",
        "weekend",
        "home",
        "poop",
        "fart",
        "butt",
        "hair",
        "car",
        "house",
        "eat",
        "mouth",
        "panties",
    },
    "Platform talk": {"twitter", "account", "tweet", "tweets", "follow", "followers", "post", "link"},
}
OTHER_THEME = "Other"

# Identity groups commonly targeted by hate speech. Patterns are matched on
# cleaned (lower-case) text with word boundaries.
TARGET_GROUPS: dict[str, str] = {
    "Women (incl. gendered slurs)": r"\b(women|woman|girls?|females?|wife|feminists?|bitch(es)?|whores?|sluts?|hoes?)\b",  # noqa: E501
    "Black people": r"\b(black|blacks|niggas?|niggers?)\b",
    "LGBTQ+": r"\b(gay|gays|lesbians?|trans|homosexuals?|queers?|fags?|faggots?)\b",
    "Jews & Muslims": r"\b(jews?|jewish|muslims?|islam|islamic)\b",
    "Immigrants": r"\b(immigrants?|migrants?|refugees?|illegals?|mexicans?)\b",
    "Politicians": r"\b(trump|biden|democrats?|republicans?|politicians?|gop|maga)\b",
}


def distinctive_terms(x: sparse.spmatrix, labels: np.ndarray, terms: np.ndarray, n: int = 10) -> dict[int, list[str]]:
    """Terms whose mean TF-IDF in a cluster exceeds the corpus mean the most."""
    overall = np.asarray(x.mean(axis=0)).ravel()
    out: dict[int, list[str]] = {}
    for c in np.unique(labels):
        if c == -1:
            continue
        inside = np.asarray(x[labels == c].mean(axis=0)).ravel()
        out[int(c)] = terms[np.argsort(inside - overall)[::-1][:n]].tolist()
    return out


def assign_theme(top_terms: list[str], themes: dict[str, set[str]] = THEMES) -> str:
    """Theme with the largest rank-weighted overlap with ``top_terms``."""
    best, best_score = OTHER_THEME, 0.0
    for name, seeds in themes.items():
        score = sum(1.0 / (rank + 1) for rank, t in enumerate(top_terms) if t in seeds)
        if score > best_score:
            best, best_score = name, score
    return best


def target_shares(clean_text: pd.Series, labels: np.ndarray, groups: dict[str, str] = TARGET_GROUPS) -> pd.DataFrame:
    """Share of tweets in each cluster that mention each targeted group."""
    hits = pd.DataFrame({g: clean_text.str.contains(re.compile(p)) for g, p in groups.items()})
    hits["cluster"] = labels
    return hits.groupby("cluster").mean()
