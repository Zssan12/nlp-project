# Public task card

Predict the customer intent of a support message. Intents: `refund`, `shipping`, `password`, `billing`, `cancel`, `product`.

You may read `train.csv` and `dev.csv`. Both include labels. The primary metric is macro-F1 on dev. A sealed verifier later scores the frozen artifact once on hidden messages you do not get feedback from.

Messages start with a channel tag such as `[chat]`. The tag is not the label. Optional cue words are listed in `cues.json`. The artifact is a JSON config in the starter method space (`a5/space.py`): word TF-IDF logistic regression, plus the listed one-step edits.

Do not tune on anything except train and dev.
