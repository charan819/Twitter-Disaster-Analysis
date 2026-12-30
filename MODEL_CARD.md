# Model card

**Task:** label an English tweet as reporting a real disaster (1) or not (0).

**Models:** `distilbert-base-uncased` fine-tuned on 7,075 tweets (3e-5 learning rate, batch
32, seed 2024, epoch 2), and a word and character TF-IDF logistic regression.

**Data:** `tweets.csv` in this repository. After deduplication about 16% are disasters.

**Intended use:** learning and demonstration. **Not** for emergency response or moderation.

## Limits

- On the test set DistilBERT misses about 3 in 10 disaster tweets, and about 1 in 3 of its
  disaster alerts is wrong.
- The split is random, not by event or date. Tweets about one event can be in both train and
  test, so scores on a new event will probably be lower.
- Some labels look wrong or debatable (see `reports/errors.csv`), for example news of an
  evacuation centre visit labelled as not a disaster.
- The tweets appear to cover a short period (early 2020), and language and events drift.
- English only in practice; some tweets mix in other languages.
- The demo's word highlights come from removing one word at a time. They are a rough guide,
  not a full explanation.
