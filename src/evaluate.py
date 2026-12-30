"""Score both models on the test set and write reports/.

Run: python -m src.evaluate
"""
import json

import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, f1_score

from .data import ROOT, load_splits
from .metrics import scores
from .models import load_baseline, load_transformer

REPORTS = ROOT / "reports"
RESAMPLES = 2000


def bootstrap(y, probs, thresholds):
    """95% intervals for F1 and PR-AUC, and for transformer minus baseline."""
    rng = np.random.default_rng(0)
    samples = {name: {"f1": [], "pr_auc": []} for name in probs}
    for _ in range(RESAMPLES):
        i = rng.integers(0, len(y), len(y))
        for name, p in probs.items():
            samples[name]["f1"].append(f1_score(y[i], p[i] >= thresholds[name]))
            samples[name]["pr_auc"].append(average_precision_score(y[i], p[i]))
    base, new = probs
    samples["difference"] = {m: np.subtract(samples[new][m], samples[base][m]) for m in ("f1", "pr_auc")}
    return {name: {m: np.percentile(v, [2.5, 97.5]).tolist() for m, v in metrics.items()}
            for name, metrics in samples.items()}


def main():
    test = load_splits()["test"]
    y = test["target"].to_numpy()
    classifiers = [load_baseline(), load_transformer()]
    probs = {c.name: c.proba(test["text"].tolist()) for c in classifiers}
    thresholds = {c.name: c.threshold for c in classifiers}

    results = {c.name: scores(y, probs[c.name], c.threshold) for c in classifiers}
    for c in classifiers:
        tn, fp, fn, tp = confusion_matrix(y, probs[c.name] >= c.threshold).ravel()
        results[c.name]["confusion"] = {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}
    intervals = bootstrap(y, probs, thresholds)

    REPORTS.mkdir(exist_ok=True)
    summary = {"test_size": len(y), "positives": int(y.sum()), "results": results, "ci95": intervals}
    (REPORTS / "metrics.json").write_text(json.dumps(summary, indent=2))

    lines = [f"# Test results ({len(y)} tweets, {int(y.sum())} disaster)", "",
             "| Model | F1 (95% CI) | Precision | Recall | PR-AUC (95% CI) | ECE |",
             "|---|---|---|---|---|---|"]
    for name, r in results.items():
        f1_lo, f1_hi = intervals[name]["f1"]
        ap_lo, ap_hi = intervals[name]["pr_auc"]
        lines.append(f"| {name} | {r['f1']:.3f} ({f1_lo:.3f} to {f1_hi:.3f}) | {r['precision']:.3f} "
                     f"| {r['recall']:.3f} | {r['pr_auc']:.3f} ({ap_lo:.3f} to {ap_hi:.3f}) | {r['ece']:.3f} |")
    d = intervals["difference"]
    lines += ["", "DistilBERT minus baseline, 95% CI (paired bootstrap):",
              f"F1 {d['f1'][0]:+.3f} to {d['f1'][1]:+.3f}, "
              f"PR-AUC {d['pr_auc'][0]:+.3f} to {d['pr_auc'][1]:+.3f}."]
    (REPORTS / "results.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # Most confident mistakes of the transformer, for error analysis.
    best = classifiers[-1]
    errors = test[["id", "keyword", "text", "target"]].assign(p_disaster=probs[best.name].round(3))
    errors = errors[(probs[best.name] >= best.threshold) != y]
    order = (errors["p_disaster"] - best.threshold).abs().sort_values(ascending=False).index
    errors.loc[order].to_csv(REPORTS / "errors.csv", index=False)


if __name__ == "__main__":
    main()
