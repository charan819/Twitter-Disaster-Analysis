"""Load tweets, remove duplicates, and write a fixed train/val/test split.

Run: python -m src.data
"""
import html
import re
from pathlib import Path

import pandas as pd
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "tweets.csv"
SPLITS = ROOT / "data" / "splits.csv"
SEED = 42
# Cosine similarity of character n-grams at or above which two tweets are "the same".
NEAR_DUPLICATE = 0.8


def clean(text: str) -> str:
    """Light cleaning for model input. Case and punctuation are kept."""
    text = html.unescape(text)
    text = re.sub(r"https?://\S+", "http", text)
    text = re.sub(r"@\w+", "@user", text)
    return " ".join(text.split())


def dedup_key(text: str) -> str:
    """Aggressive normalization, used only to find duplicates."""
    text = html.unescape(text).lower()
    text = re.sub(r"https?://\S+|@\w+", " ", text)
    return " ".join(re.findall(r"[a-z0-9]+", text))


def similarity_vectors(keys):
    return TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5)).fit_transform(keys)


def cluster(keys: list[str]):
    """Label each key with a cluster id; near-duplicates are linked transitively."""
    vectors = similarity_vectors(keys)
    neighbors = NearestNeighbors(metric="cosine", radius=1 - NEAR_DUPLICATE).fit(vectors)
    graph = neighbors.radius_neighbors_graph(vectors, mode="connectivity")
    return connected_components(graph, directed=False)[1]


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one tweet per cluster. Drop clusters whose labels disagree."""
    df = df.assign(key=df["text"].map(dedup_key))
    df = df[df["key"] != ""].reset_index(drop=True)
    df["cluster"] = cluster(df["key"].tolist())
    agree = df.groupby("cluster")["target"].transform("nunique") == 1
    return df[agree].drop_duplicates("cluster").reset_index(drop=True)


def make_splits(df: pd.DataFrame) -> pd.DataFrame:
    """Stratified 70/15/15 split."""
    train, rest = train_test_split(df, test_size=0.3, stratify=df["target"], random_state=SEED)
    val, test = train_test_split(rest, test_size=0.5, stratify=rest["target"], random_state=SEED)
    parts = [train.assign(split="train"), val.assign(split="val"), test.assign(split="test")]
    return pd.concat(parts).sort_values("id")


def load_raw() -> pd.DataFrame:
    return pd.read_csv(RAW, encoding="utf-8-sig")


def load_splits() -> dict[str, pd.DataFrame]:
    df = load_raw().merge(pd.read_csv(SPLITS), on="id", validate="one_to_one")
    df["clean"] = df["text"].map(clean)
    return {name: part.reset_index(drop=True) for name, part in df.groupby("split")}


def main():
    raw = load_raw()
    kept = make_splits(deduplicate(raw))
    SPLITS.parent.mkdir(exist_ok=True)
    kept[["id", "split"]].to_csv(SPLITS, index=False)
    print(f"raw rows: {len(raw)}, kept: {len(kept)}, removed: {len(raw) - len(kept)}")
    print(kept.groupby("split")["target"].agg(["size", "mean"]))


if __name__ == "__main__":
    main()
