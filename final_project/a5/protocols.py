"""Two search policies over the same proposals and the same dev metric.

Independent attempts: each proposal edits the starter, then is discarded.
The submitted artifact is the single edit with the best dev score, or the
starter if no edit improves it.

Iterative revision: proposals are applied in the same order to the current
artifact. An edit is kept only when dev macro-F1 strictly increases.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Callable

EvaluateFn = Callable[[dict], float]
ApplyFn = Callable[[dict, str], dict]


def run_pair(proposals: list[str], starter: dict, apply_fn: ApplyFn, evaluate_fn: EvaluateFn) -> dict:
    starter_score = float(evaluate_fn(deepcopy(starter)))
    independent = []
    best_config = deepcopy(starter)
    best_score = starter_score
    best_name = "starter"
    for name in proposals:
        config = apply_fn(starter, name)
        score = float(evaluate_fn(config))
        improved = score > best_score
        independent.append(
            {
                "mutation": name,
                "dev": score,
                "dev_before": starter_score,
                "kept": improved and score >= best_score,
                "config": config,
            }
        )
        if score > best_score:
            best_config = deepcopy(config)
            best_score = score
            best_name = name

    current = deepcopy(starter)
    current_score = starter_score
    iterative = []
    for name in proposals:
        config = apply_fn(current, name)
        score = float(evaluate_fn(config))
        kept = score > current_score
        iterative.append(
            {
                "mutation": name,
                "dev": score,
                "dev_before": current_score,
                "kept": kept,
                "config": deepcopy(config),
            }
        )
        if kept:
            current = deepcopy(config)
            current_score = score

    return {
        "starter": {"dev": starter_score, "config": deepcopy(starter), "mutation": "starter"},
        "independent": {
            "history": independent,
            "final": {"dev": best_score, "config": best_config, "mutation": best_name},
            "evaluations": len(proposals),
        },
        "iterative": {
            "history": iterative,
            "final": {"dev": current_score, "config": deepcopy(current), "mutation": "kept-lineage"},
            "evaluations": len(proposals),
            "n_kept": sum(1 for step in iterative if step["kept"]),
        },
    }
