"""Tweet normalisation for bag-of-words clustering."""

from __future__ import annotations

import html
import re

URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
# The upstream export replaced emoji with runs of underscores.
EMOJI_PLACEHOLDER_RE = re.compile(r"_{2,}")
NON_ALPHA_RE = re.compile(r"[^a-z#'\s]")
REPEAT_RE = re.compile(r"(.)\1{2,}")
SPACE_RE = re.compile(r"\s+")


def clean_tweet(text: str) -> str:
    """Lower-case a tweet and strip URLs, mentions, emoji placeholders and noise.

    Hashtags are kept as words (``#letsgobrandon`` -> ``letsgobrandon``) because
    they carry most of the topical signal in short tweets.
    """
    text = html.unescape(text).lower()
    text = text.replace("’", "'")
    text = URL_RE.sub(" ", text)
    text = MENTION_RE.sub(" ", text)
    text = EMOJI_PLACEHOLDER_RE.sub(" ", text)
    text = NON_ALPHA_RE.sub(" ", text)
    text = text.replace("#", " ")
    text = REPEAT_RE.sub(r"\1\1", text)
    return SPACE_RE.sub(" ", text).strip()
