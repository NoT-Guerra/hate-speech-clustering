import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from hate_clusters import analysis, cluster, data, embeddings, features
from hate_clusters.preprocess import clean_tweet


def test_clean_tweet_strips_noise():
    raw = "RT @someone: I’m SOOOO done &amp; tired __ https://t.co/abc #LetsGo"
    assert clean_tweet(raw) == "rt i'm soo done tired letsgo"


def test_find_2022_start_locates_boundary():
    legacy = [f"RT @a: old tweet {i} #mkr" for i in range(30)]
    new = [f"new tweet {i}" for i in range(30)]
    df = pd.DataFrame({"text": legacy + new, "label": 1.0})
    assert data.find_2022_start(df, window=10) == 30


def test_select_2022_end_to_end():
    legacy = [f"RT @a: old tweet {i} #mkr" for i in range(600)]
    new = [f"new tweet {i}" for i in range(600)] + ["new tweet 0", "late RT @x relic"]
    df = pd.DataFrame({"text": legacy + new, "label": 1.0})
    out = data.select_2022(df)
    assert len(out) == 600
    assert not out["text"].str.contains("RT @").any()


def test_find_start_raises_when_everything_is_legacy():
    df = pd.DataFrame({"text": ["RT @a: x"] * 20, "label": 0.0})
    with pytest.raises(ValueError):
        data.find_2022_start(df, window=5)


def test_embed_weights_and_normalises():
    vectors = {"a": np.array([1.0, 0.0], dtype=np.float32), "b": np.array([0.0, 1.0], dtype=np.float32)}
    out = embeddings.embed([["a"], ["b"], ["a", "b"], ["zzz"]], vectors, {"a": 1.0, "b": 3.0}, remove_pc=False)
    np.testing.assert_allclose(np.linalg.norm(out[:3], axis=1), 1.0, rtol=1e-6)
    assert out[2, 1] > out[2, 0]  # "b" has the larger idf weight
    assert np.all(out[3] == 0)  # no known word -> zero vector


def test_load_vectors_filters_vocabulary(tmp_path):
    f = tmp_path / "vec.txt"
    f.write_text("3 2\nhello 0.1 0.2\nworld 0.3 0.4\nskip 9 9\n")
    vecs = embeddings.load_vectors(f, {"hello", "world"})
    assert set(vecs) == {"hello", "world"}
    np.testing.assert_allclose(vecs["world"], [0.3, 0.4])


def test_distinctive_terms_and_theme():
    x = sparse.csr_matrix(np.array([[1.0, 0, 0], [1.0, 0, 0], [0, 1.0, 1.0], [0, 1.0, 1.0]]))
    labels = np.array([0, 0, 1, 1])
    top = analysis.distinctive_terms(x, labels, np.array(["porn", "trump", "biden"]), n=2)
    assert top[0][0] == "porn"
    assert analysis.assign_theme(top[1]) == "Politics & society"
    assert analysis.assign_theme(["qwerty"]) == analysis.OTHER_THEME


def test_target_shares():
    text = pd.Series(["women are great", "nothing here", "trump again", "jews and muslims"])
    shares = analysis.target_shares(text, np.array([0, 0, 1, 1]))
    assert shares.loc[0, "Women (incl. gendered slurs)"] == 0.5
    assert shares.loc[1, "Politicians"] == 0.5
    assert shares.loc[1, "Jews & Muslims"] == 0.5


def test_clustering_recovers_separated_groups():
    rng = np.random.default_rng(0)
    x = np.vstack([rng.normal(0, 0.1, (60, 5)), rng.normal(5, 0.1, (60, 5))])
    labels = cluster.kmeans(x, 2)
    assert len(set(labels[:60])) == 1 and labels[0] != labels[-1]
    sel = cluster.select_k(x, range(2, 5), sample_size=100)
    assert sel.ks[int(np.argmax(sel.silhouette))] == 2
    assert cluster.agreement(labels, labels) == pytest.approx(1.0)


def test_tokenize_removes_stopwords():
    assert features.tokenize(pd.Series(["the cat is a bitch"])) == [["cat", "bitch"]]
