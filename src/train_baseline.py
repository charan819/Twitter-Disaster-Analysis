"""TF-IDF + logistic regression. Fit on train, tune on validation.

Run: python -m src.train_baseline
"""
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.pipeline import make_pipeline, make_union

from .data import load_splits
from .metrics import apply_temperature, best_threshold, fit_temperature
from .models import BASELINE


def build(c: float):
    features = make_union(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=3, sublinear_tf=True),
    )
    return make_pipeline(features, LogisticRegression(C=c, class_weight="balanced", max_iter=2000))


def main():
    splits = load_splits()
    train, val = splits["train"], splits["val"]
    y_val = val["target"].to_numpy()

    best = None
    for c in (0.1, 0.3, 1, 3, 10):
        pipeline = build(c).fit(train["clean"].tolist(), train["target"])
        p = pipeline.predict_proba(val["clean"].tolist())[:, 1]
        ap = average_precision_score(y_val, p)
        print(f"C={c}: val PR-AUC {ap:.4f}")
        if best is None or ap > best[0]:
            best = (ap, pipeline, p, c)

    _, pipeline, p, c = best
    temperature = fit_temperature(y_val, p)
    threshold = best_threshold(y_val, apply_temperature(p, temperature))
    BASELINE.parent.mkdir(exist_ok=True)
    joblib.dump({"pipeline": pipeline,
                 "settings": {"c": c, "temperature": temperature, "threshold": threshold}}, BASELINE)
    print(f"saved C={c}, temperature={temperature:.2f}, threshold={threshold:.3f}")


if __name__ == "__main__":
    main()
