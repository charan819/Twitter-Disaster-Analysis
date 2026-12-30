# Test results (1517 tweets, 249 disaster)

| Model | F1 (95% CI) | Precision | Recall | PR-AUC (95% CI) | ECE |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.565 (0.506 to 0.621) | 0.698 | 0.474 | 0.672 (0.613 to 0.727) | 0.086 |
| DistilBERT | 0.670 (0.624 to 0.716) | 0.641 | 0.703 | 0.770 (0.722 to 0.815) | 0.043 |

DistilBERT minus baseline, 95% CI (paired bootstrap):
F1 +0.057 to +0.156, PR-AUC +0.064 to +0.133.
