# Clustering abusive tweets from 2022

Unsupervised analysis of abusive and offensive tweets collected on Twitter (now X) in 2022.
Tweets are embedded with GloVe Twitter vectors, projected with UMAP and grouped with K-means;
HDBSCAN is used as a density-based comparison. Every cluster is then read and named by hand,
and checked for which social groups it mentions.

> **About this project.** This is a reconstruction, not the original. During the Maggioli
> Bootcamp/hackathon 2022 my team analysed hate speech in tweets by clustering them. None of
> the original code or data was kept, so this repository redoes a similar analysis from
> scratch on a public dataset of tweets from the same year. Choices, numbers and findings
> below are those of this rebuild only. A supervised companion project lives in
> [hate-speech-classifier](https://github.com/NoT-Guerra/hate-speech-classifier).

**Content warning:** the data and the cluster descriptions contain slurs, sexual content and
abusive language. They are quoted only to describe what the clusters contain.

## Data

[AH-98/Hate-Speech-Dataset](https://github.com/AH-98/Hate-Speech-Dataset) (*Hate Speech
Dataset - 2022.csv*, 34k rows, English, published December 2022). The file is a
concatenation of two parts:

| part | rows | what it is |
|---|---|---|
| first ~15k rows | legacy | older tweets from Waseem & Hovy (2016): `RT @` prefixes, `http://t.co` links, `#MKR` TV-show tweets |
| rest | **16,550** after de-duplication | tweets collected in 2022 by searching for profanity and slurs; almost all labelled abusive |

`data.select_2022()` finds the boundary automatically (first row after which a rolling
500-row window has under 2% legacy markers), drops stray legacy rows and duplicates.
After cleaning and dropping tweets with fewer than three content words, **15,608 tweets**
are clustered.

The dataset is downloaded at run time and is not redistributed here, because its
repository states no licence. No X/Twitter API is used.

## Method

| step | choice | why |
|---|---|---|
| cleaning | lower-case, strip URLs, mentions, emoji placeholders, repeated letters; keep hashtag words | hashtags carry most of the topic in short tweets |
| embedding | IDF-weighted mean of [GloVe Twitter 100d](https://nlp.stanford.edu/projects/glove/) vectors, first principal component removed (SIF, Arora et al. 2017) | trained on 2B tweets, so slang, profanity and hashtags are covered (75% of the vocabulary, most of the frequent words) |
| reduction | UMAP to 10 dimensions, cosine, 30 neighbours | K-means on the raw 100-d vectors gave silhouettes near 0.01; in UMAP space it reaches 0.30 |
| clustering | K-means, k from 4 to 24, best silhouette | **k = 12** (silhouette 0.295) |
| comparison | HDBSCAN on the same UMAP space | tests whether there are truly separate dense groups |
| interpretation | most distinctive TF-IDF terms per cluster, 5 sample tweets, hand-written names in `config/cluster_names.json` | clusters must be read, not just counted |
| target groups | keyword match for women, Black people, LGBTQ+, Jews and Muslims, immigrants, politicians | which groups each cluster talks about |

## Results

| # | cluster (hand label) | tweets | most distinctive words |
|---|---|---:|---|
| 5 | Opinions & rants | 2,464 | people, know, think, word, things |
| 3 | Gender, sexual violence, abortion | 2,441 | sexual, women, assault, rape, abortion, court, trump |
| 9 | Sexual & bodily talk | 2,201 | eat, panties, hair, fart, butt |
| 8 | TV, games & sport | 2,158 | beavis, butthead, game, movie, season |
| 0 | Everyday anecdotes | 1,899 | car, got, hours, work, walk |
| 1 | NSFW promotion | 1,563 | horny, porn, nsfw, dm, milf |
| 6 | Slurs & direct insults | 1,522 | bitch, hoes, fuck, mothafuck |
| 7 | Twitter meta & cam spam | 842 | livesex, twitter, account, follow |
| 11 | Multilingual slang | 373 | hore, ya, yo, ke, le |
| 2 | Porn-bot handles | 75 | xx, videos, vidio, clips |
| 10 | Templated jokes | 54 | "... is a worthy replacement for your ... sock" |
| 4 | Templated bot replies | 16 | "Blah blah, I don't care about your ... miss ..., go to stripclub" |

![Cluster sizes](docs/figures/cluster_sizes.png)

![UMAP map of the clusters](docs/figures/cluster_map.png)

![Groups mentioned per cluster](docs/figures/target_groups.png)

<details>
<summary>Choosing k</summary>

![Silhouette by k](docs/figures/k_selection.png)

</details>

What comes out:

- **Most "abusive" tweets are not hate speech.** The data was collected by searching for
  swear words, and the clusters show it: profanity in everyday stories, TV and gaming
  chatter, sexual talk and porn promotion make up most of the corpus. Hate in the strict
  sense (attacks on a group) is a minority spread over a few clusters.
- **Women are by far the most mentioned target.** Gendered slurs and references to women
  appear in 24% of the *Slurs & direct insults* cluster and in 13-43% of the
  sexual-spam clusters. The *Gender, sexual violence, abortion* cluster is the most
  political one: it is where 2022 topics show up (the US abortion ruling, sexual assault,
  Trump and Biden).
- **Some groups barely appear.** Jews, Muslims and immigrants are almost never mentioned,
  unlike in older hate-speech corpora built around those targets. This reflects how the
  2022 tweets were searched for, not their absence on the platform.
- **Bots form the only truly separate clusters.** The three smallest clusters are
  near-identical template tweets (porn-bot handles, joke and reply templates). They sit far
  away from everything else in the UMAP map.
- **The rest is a continuum, not separate islands.** HDBSCAN on the same space finds one
  group with 89% of the tweets plus three small ones (8% noise); its agreement with K-means
  is near zero (ARI 0.01). The 12 K-means clusters are useful slices of a continuous space
  of topics, which matches the moderate silhouette (0.30).

### Limits

- Search-by-keyword collection: clusters partly mirror the search terms
  (e.g. `hiscock`, `pimper`, `playgirl` are search keywords, not topics).
- Bag-of-words embeddings ignore word order and sarcasm; a sentence-transformer
  model would likely give cleaner topics.
- The hand labels belong to the reference run (k = 12, seed 0). If k, the seed or library
  versions change, the clusters may be renumbered and the labels must be checked again.
- Target-group shares are keyword matches on cleaned text, not annotations.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
PYTHONPATH=src python scripts/run_pipeline.py          # k chosen by silhouette
PYTHONPATH=src python scripts/run_pipeline.py --k 8    # or force k
```

The first run downloads the dataset (4 MB) and GloVe Twitter (400 MB) into `data/`.
A full run takes about two minutes on a laptop CPU. Outputs go to `outputs/`:
`cluster_summary.csv`, `assignments.csv`, `metrics.json` (with sample tweets per cluster)
and four figures (k selection, UMAP map, cluster sizes, target groups).

## Project layout

```
src/hate_clusters/
  data.py         download, 2022-portion selection, de-duplication
  preprocess.py   tweet cleaning
  features.py     TF-IDF and tokenisation
  embeddings.py   GloVe Twitter loading and SIF sentence embeddings
  cluster.py      K-means, k selection, HDBSCAN, agreement
  analysis.py     distinctive terms, themes, target-group shares
  plots.py        figures
scripts/run_pipeline.py
config/cluster_names.json   hand labels for the reference run
tests/                      unit tests (run in CI, no downloads)
```

```bash
pip install -r requirements-dev.txt
pytest -q && ruff check .
```

## References

- Pennington, Socher, Manning (2014). *GloVe: Global Vectors for Word Representation.*
- Arora, Liang, Ma (2017). *A Simple but Tough-to-Beat Baseline for Sentence Embeddings.*
- McInnes, Healy, Melville (2018). *UMAP: Uniform Manifold Approximation and Projection.*
- Campello, Moulavi, Sander (2013). *Density-Based Clustering Based on Hierarchical Density Estimates.*
- Waseem, Hovy (2016). *Hateful Symbols or Hateful People?* (source of the legacy rows)

## Licence

Code: MIT. The dataset and the GloVe vectors keep their own terms and are not included.
