"""Train the artifact config and predict labels.

TF-IDF sees the prepared text (optional channel strip, optional prefix).
The cue lexicon and the channel indicator read the original utterance, so
those edits are real feature choices rather than another view of a truncated string.
"""

from __future__ import annotations

import re
import warnings

import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import LabelEncoder

from a5.data import CHANNELS, CUES, INTENTS

_CHANNEL = re.compile(r"\[([a-z]+)\]")
_LEXICON = [word for intent in INTENTS for word in CUES[intent]]


def prepare_text(text: str, config: dict) -> str:
    updated = text
    if config.get("strip_channel"):
        updated = _CHANNEL.sub(" ", updated)
    prefix = int(config.get("prefix_tokens") or 0)
    if prefix > 0:
        updated = " ".join(updated.split()[:prefix])
    return updated


def _lexicon_matrix(texts: list[str]):
    rows = []
    for text in texts:
        tokens = set(text.lower().split())
        rows.append([1.0 if word in tokens else 0.0 for word in _LEXICON])
    return sparse.csr_matrix(np.asarray(rows, dtype=np.float64))


def _channel_matrix(texts: list[str]):
    rows = []
    for text in texts:
        match = _CHANNEL.search(text.lower())
        tag = match.group(1) if match else ""
        rows.append([1.0 if tag == channel else 0.0 for channel in CHANNELS])
    return sparse.csr_matrix(np.asarray(rows, dtype=np.float64))


def fit_predict(config: dict, train_texts: list[str], train_labels: list[str], test_texts: list[str]) -> list[str]:
    train_view = [prepare_text(text, config) for text in train_texts]
    test_view = [prepare_text(text, config) for text in test_texts]
    word = TfidfVectorizer(
        ngram_range=(1, int(config["word_ngram_hi"])),
        max_features=int(config["max_features"]),
        min_df=int(config["min_df"]),
        sublinear_tf=bool(config["sublinear_tf"]),
        stop_words=config.get("stop_words"),
    )
    train_blocks = [word.fit_transform(train_view)]
    test_blocks = [word.transform(test_view)]
    if config.get("use_char"):
        char = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=2000, min_df=2)
        train_blocks.append(char.fit_transform(train_view))
        test_blocks.append(char.transform(test_view))
    if config.get("use_cue_lexicon"):
        train_blocks.append(_lexicon_matrix(train_texts))
        test_blocks.append(_lexicon_matrix(test_texts))
    if config.get("use_channel_feature"):
        train_blocks.append(_channel_matrix(train_texts))
        test_blocks.append(_channel_matrix(test_texts))
    x_train = sparse.hstack(train_blocks).tocsr()
    x_test = sparse.hstack(test_blocks).tocsr()
    encoder = LabelEncoder()
    y_train = encoder.fit_transform(train_labels)
    clf = LogisticRegression(
        C=float(config["C"]),
        max_iter=800,
        solver="lbfgs",
        class_weight=config.get("class_weight"),
        random_state=int(config["random_state"]),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        clf.fit(x_train, y_train)
    return encoder.inverse_transform(clf.predict(x_test)).tolist()


def macro_f1(y_true: list[str], y_pred: list[str]) -> float:
    return float(f1_score(y_true, y_pred, average="macro", labels=INTENTS, zero_division=0))


def score_texts(config: dict, train_rows: list[dict], test_rows: list[dict]) -> dict:
    pred = fit_predict(
        config,
        [row["text"] for row in train_rows],
        [row["label"] for row in train_rows],
        [row["text"] for row in test_rows],
    )
    labels = [row["label"] for row in test_rows]
    return {
        "macro_f1": macro_f1(labels, pred),
        "accuracy": float(accuracy_score(labels, pred)),
        "predictions": [
            {"id": row["id"], "label": row["label"], "prediction": guess}
            for row, guess in zip(test_rows, pred)
        ],
    }
