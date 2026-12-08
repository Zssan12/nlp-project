"""Public method space. The search policies share this catalog.

Each mutation edits the starter artifact in one place. Mutations compose:
applying two names stacks both edits. Independent attempts apply each name
to the starter only; iterative revision applies the next name to whatever
artifact it has kept.
"""

from __future__ import annotations

STARTER = {
    "C": 0.1,
    # 20 is the only cap in {10, 20, 40, 80} that is above chance and still
    # below the visible channel shortcut. Chosen before the five-seed run.
    "max_features": 20,
    "word_ngram_hi": 1,
    "use_char": False,
    "class_weight": None,
    "sublinear_tf": False,
    "stop_words": None,
    "strip_channel": False,
    "use_cue_lexicon": False,
    "use_channel_feature": False,
    "prefix_tokens": 0,
    "min_df": 1,
    "random_state": 0,
}

# One edit each. Values replace the starter field; they do not toggle.
MUTATIONS = {
    "word_bigrams": {"word_ngram_hi": 2},
    "word_trigrams": {"word_ngram_hi": 3},
    "char_ngrams": {"use_char": True},
    "less_reg": {"C": 1.0},
    "strong_fit": {"C": 10.0},
    "balanced": {"class_weight": "balanced"},
    "sublinear_tf": {"sublinear_tf": True},
    "stopwords": {"stop_words": "english"},
    "strip_channel": {"strip_channel": True},
    "cue_lexicon": {"use_cue_lexicon": True},
    "channel_feature": {"use_channel_feature": True},
    "prefix4": {"prefix_tokens": 4},
    "more_features": {"max_features": 4000},
    "min_df2": {"min_df": 2},
}

# Author reference. Not a search proposal. Used only to show the task has headroom.
REFERENCE = {
    **STARTER,
    "C": 1.0,
    "max_features": 4000,
    "word_ngram_hi": 2,
    "strip_channel": True,
    "use_cue_lexicon": True,
    "use_channel_feature": False,
    "prefix_tokens": 0,
}


def apply_mutation(config: dict, name: str) -> dict:
    if name not in MUTATIONS:
        raise KeyError(name)
    out = dict(config)
    out.update(MUTATIONS[name])
    return out


def proposal_order(seed: int, budget: int) -> list[str]:
    """Same proposal list for both policies at a given seed."""
    import numpy as np

    names = list(MUTATIONS)
    rng = np.random.default_rng(seed)
    rng.shuffle(names)
    if budget < 1 or budget > len(names):
        raise ValueError(f"budget must be in 1..{len(names)}")
    return names[:budget]
