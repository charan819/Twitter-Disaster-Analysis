import numpy as np
import pandas as pd
import pytest

from src.data import (NEAR_DUPLICATE, dedup_key, deduplicate, load_splits,
                      similarity_vectors)
from src.metrics import best_threshold


@pytest.fixture(scope="module")
def splits():
    return load_splits()


def test_dedup_ignores_case_links_mentions_and_punctuation():
    assert dedup_key("Fire downtown! https://t.co/a @bob") == dedup_key("fire downtown https://t.co/b")


def test_conflicting_duplicates_are_dropped():
    df = pd.DataFrame({"id": [0, 1, 2], "target": [1, 0, 0],
                       "text": ["Bridge collapsed today", "bridge collapsed today!", "I love my cat"]})
    assert deduplicate(df)["id"].tolist() == [2]


def test_no_tweet_appears_twice(splits):
    df = pd.concat(splits.values())
    assert df["id"].is_unique
    assert df["text"].map(dedup_key).is_unique


@pytest.mark.parametrize("a,b", [("train", "val"), ("train", "test"), ("val", "test")])
def test_no_near_duplicates_across_splits(splits, a, b):
    keys_a = splits[a]["text"].map(dedup_key).tolist()
    keys_b = splits[b]["text"].map(dedup_key).tolist()
    vectors = similarity_vectors(keys_a + keys_b)
    similarity = vectors[:len(keys_a)] @ vectors[len(keys_a):].T
    # IDF weights differ slightly from the full corpus, hence the small margin.
    assert similarity.max() < NEAR_DUPLICATE + 0.05


def test_splits_are_stratified(splits):
    rates = [part["target"].mean() for part in splits.values()]
    assert max(rates) - min(rates) < 0.01


def test_threshold_separates_clean_data():
    y = np.array([0, 0, 1, 1])
    t = best_threshold(y, np.array([0.1, 0.2, 0.7, 0.9]))
    assert 0.2 < t <= 0.7
