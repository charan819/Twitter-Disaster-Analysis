# Disaster tweet classifier

Is a tweet reporting a real disaster? A TF-IDF baseline and a fine-tuned DistilBERT,
compared on a test set with no duplicate leakage, with a local demo.

![Demo showing both models on the same tweet](docs/demo.png)

## Results

Test set: 1,517 tweets, 249 of them disasters.

| Model | F1 (95% CI) | Precision | Recall | PR-AUC (95% CI) | ECE |
|---|---|---|---|---|---|
| TF-IDF + logistic regression | 0.565 (0.506 to 0.621) | 0.698 | 0.474 | 0.672 (0.613 to 0.727) | 0.086 |
| DistilBERT | 0.670 (0.624 to 0.716) | 0.641 | 0.703 | 0.770 (0.722 to 0.815) | 0.043 |

PR-AUC summarizes precision and recall over all thresholds (higher is better). ECE is the
gap between predicted probabilities and actual rates (lower is better).

DistilBERT's gain in F1 is +0.057 to +0.156 (95% paired bootstrap). It finds more disasters
(175 of 249, against 118) at the cost of more false alarms (98, against 51).

Earlier versions of this project reported up to 98% accuracy. That came from duplicating
disaster tweets before the train/test split, so those numbers are not comparable.

## Run it

Python 3.11. A GPU is optional but speeds up training. The commands below are for
PowerShell; in Command Prompt, activate with `.venv\Scripts\activate`.

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt

python -m src.data               # write data/splits.csv
python -m src.train_baseline
python -m src.train_transformer  # downloads distilbert-base-uncased
python -m src.evaluate           # write reports/
python app.py                    # demo at http://127.0.0.1:7860
pytest
```

Trained weights are not in git, so train both models before starting the demo.

## Demo

Type a tweet to see both models' verdicts and probabilities. Red words raise the disaster
score and blue words lower it, measured by removing one word at a time.

## Project layout

| Path | Contents |
|---|---|
| `tweets.csv` | Labelled tweets (`id`, `keyword`, `location`, `text`, `target`) |
| `src/data.py` | Cleaning, deduplication and splitting |
| `src/train_baseline.py`, `src/train_transformer.py` | Training |
| `src/evaluate.py` | Test metrics and confidence intervals |
| `src/models.py`, `src/metrics.py` | Shared model loading and scoring |
| `app.py` | Gradio demo |
| `tests/` | Leakage, split and threshold checks |
| `data/splits.csv` | Which split each kept tweet belongs to |
| `reports/` | Results and the transformer's mistakes |

## Method

- **Duplicates:** tweets are compared ignoring case, links, mentions and punctuation, then
  grouped when their character n-gram cosine similarity is 0.8 or more. One tweet per group
  is kept, and groups with conflicting labels are dropped. 11,370 rows become 10,108.
- **Split:** stratified 70/15/15, saved in `data/splits.csv`.
- **Tuning:** model settings, epoch, seed, temperature and decision threshold are chosen on
  validation data. The test set is used only by `src/evaluate.py`.

- **Models:** the baseline uses word and character TF-IDF with logistic regression. The
  transformer is `distilbert-base-uncased`, fine-tuned with three seeds. Both use the text only.

## Limits

This is a learning project, not an emergency tool. The split is random rather than by event
or date, so scores on a new event will probably be lower, and some labels look wrong.

See [MODEL_CARD.md](MODEL_CARD.md) for details and `reports/errors.csv` for the mistakes.
