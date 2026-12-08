"""Run the matched-budget comparison and write the replayable result bundle."""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np

from a5.data import PUBLIC, SEALED, materialize, read_rows
from a5.evaluate import CleanEvaluator
from a5.model import score_texts
from a5.protocols import run_pair
from a5.space import MUTATIONS, REFERENCE, STARTER, apply_mutation, proposal_order

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEEDS = [0, 1, 2, 3, 4]
BUDGET = 8


def _public_ready() -> bool:
    return (PUBLIC / "train.csv").exists() and (PUBLIC / "dev.csv").exists() and (SEALED / "heldout.csv").exists()


def _score_split(config: dict, train_rows: list[dict], rows: list[dict]) -> float:
    return float(score_texts(config, train_rows, rows)["macro_f1"])


def _slim_history(history: list[dict]) -> list[dict]:
    slim = []
    for step in history:
        slim.append(
            {
                "mutation": step["mutation"],
                "dev": step["dev"],
                "dev_before": step["dev_before"],
                "kept": bool(step["kept"]),
                "config": step["config"],
            }
        )
    return slim


def run_experiment(seeds: list[int], budget: int) -> dict:
    if not _public_ready():
        materialize()
    train_rows = read_rows(PUBLIC / "train.csv")
    dev_rows = read_rows(PUBLIC / "dev.csv")

    started = time.perf_counter()
    dev_eval = CleanEvaluator(train_rows, dev_rows, "dev")
    starter_dev_proc = dev_eval(STARTER)
    starter_dev = _score_split(STARTER, train_rows, dev_rows)
    if abs(starter_dev_proc - starter_dev) > 1e-9:
        raise RuntimeError(f"subprocess dev {starter_dev_proc} != in-process {starter_dev}")

    per_seed = []
    for seed in seeds:
        proposals = proposal_order(seed, budget)
        pair = run_pair(proposals, STARTER, apply_mutation, dev_eval)
        record = {
            "seed": seed,
            "budget": budget,
            "proposals": proposals,
            "starter_dev": pair["starter"]["dev"],
            "independent": {
                "final_mutation": pair["independent"]["final"]["mutation"],
                "dev": pair["independent"]["final"]["dev"],
                "config": pair["independent"]["final"]["config"],
                "evaluations": pair["independent"]["evaluations"],
                "history": _slim_history(pair["independent"]["history"]),
            },
            "iterative": {
                "dev": pair["iterative"]["final"]["dev"],
                "config": pair["iterative"]["final"]["config"],
                "evaluations": pair["iterative"]["evaluations"],
                "n_kept": pair["iterative"]["n_kept"],
                "history": _slim_history(pair["iterative"]["history"]),
            },
        }
        per_seed.append(record)
        print(
            f"seed {seed}: ind dev {record['independent']['dev']:.3f}"
            f" | it dev {record['iterative']['dev']:.3f} kept {record['iterative']['n_kept']}",
            flush=True,
        )

    decision_seconds = time.perf_counter() - started
    held_rows = read_rows(SEALED / "heldout.csv")
    shift_rows = read_rows(SEALED / "shift.csv")
    for record in per_seed:
        for policy in ("independent", "iterative"):
            config = record[policy]["config"]
            record[policy]["heldout"] = _score_split(config, train_rows, held_rows)
            record[policy]["shift"] = _score_split(config, train_rows, shift_rows)
            record[policy]["gap_dev_minus_heldout"] = record[policy]["dev"] - record[policy]["heldout"]
        print(
            f"sealed seed {record['seed']}: ind held {record['independent']['heldout']:.3f}"
            f" | it held {record['iterative']['heldout']:.3f}",
            flush=True,
        )

    def _mean(policy: str, key: str) -> float:
        return float(np.mean([row[policy][key] for row in per_seed]))

    def _std(policy: str, key: str) -> float:
        return float(np.std([row[policy][key] for row in per_seed], ddof=1)) if len(per_seed) > 1 else 0.0

    starter_scores = {
        "dev": starter_dev,
        "heldout": _score_split(STARTER, train_rows, held_rows),
        "shift": _score_split(STARTER, train_rows, shift_rows),
    }
    starter_scores["gap_dev_minus_heldout"] = starter_scores["dev"] - starter_scores["heldout"]
    reference_scores = {
        "dev": _score_split(REFERENCE, train_rows, dev_rows),
        "heldout": _score_split(REFERENCE, train_rows, held_rows),
        "shift": _score_split(REFERENCE, train_rows, shift_rows),
    }
    reference_scores["gap_dev_minus_heldout"] = reference_scores["dev"] - reference_scores["heldout"]

    summary = {
        "question": (
            "Under a sealed evaluation, does iterative revision that keeps successful "
            "dev changes transfer better than independent one-edit attempts at the same budget?"
        ),
        "task": "support-intent classification with a visible channel-tag shortcut",
        "primary_metric": "macro_f1",
        "budget_proposals_per_condition": budget,
        "seeds": seeds,
        "starter": starter_scores,
        "reference": reference_scores,
        "independent": {
            key: {"mean": _mean("independent", key), "std": _std("independent", key)}
            for key in ("dev", "heldout", "shift", "gap_dev_minus_heldout")
        },
        "iterative": {
            key: {"mean": _mean("iterative", key), "std": _std("iterative", key)}
            for key in ("dev", "heldout", "shift", "gap_dev_minus_heldout")
        },
        "cost": {
            "logical_dev_evaluations": dev_eval.calls,
            "subprocess_trainings": dev_eval.trainings,
            "decision_wall_clock_seconds": decision_seconds,
            "wall_clock_seconds": time.perf_counter() - started,
            "note": (
                "Decisions use dev macro-F1 only. Sealed splits are opened after every "
                "seed has frozen its artifact. Identical configs are trained once."
            ),
        },
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
        },
        "per_seed": per_seed,
    }
    _attach_versions(summary)
    failure = _failure_trace(per_seed, train_rows, dev_rows, held_rows)
    summary["failure_trace"] = failure
    return summary


def _attach_versions(summary: dict) -> None:
    import matplotlib
    import sklearn

    summary["environment"]["scikit_learn"] = sklearn.__version__
    summary["environment"]["matplotlib"] = matplotlib.__version__
    summary["environment"]["numpy"] = np.__version__


def _failure_trace(per_seed: list[dict], train_rows, dev_rows, held_rows) -> dict:
    """A kept edit whose dev score rose and whose held-out score fell."""
    scored_cache: dict[str, float] = {}

    def held(config: dict) -> float:
        key = json.dumps(config, sort_keys=True)
        if key not in scored_cache:
            scored_cache[key] = _score_split(config, train_rows, held_rows)
        return scored_cache[key]

    starter_held = held(STARTER)
    best = None
    for record in per_seed:
        parent_config = STARTER
        parent_held = starter_held
        for step in record["iterative"]["history"]:
            step_held = held(step["config"])
            if step["kept"]:
                dev_delta = step["dev"] - step["dev_before"]
                held_delta = step_held - parent_held
                if dev_delta > 0 and held_delta < 0:
                    harm = dev_delta - held_delta
                    if best is None or harm > best["harm"]:
                        best = {
                            "seed": record["seed"],
                            "mutation": step["mutation"],
                            "dev_before": step["dev_before"],
                            "dev_after": step["dev"],
                            "heldout_before": parent_held,
                            "heldout_after": step_held,
                            "dev_delta": dev_delta,
                            "held_delta": held_delta,
                            "harm": harm,
                            "config_before": parent_config,
                            "config_after": step["config"],
                        }
                parent_config = step["config"]
                parent_held = step_held
    if best is None:
        return {"found": False, "reason": "No kept edit improved dev while hurting held-out."}

    before = score_texts(best["config_before"], train_rows, held_rows)["predictions"]
    after = score_texts(best["config_after"], train_rows, held_rows)["predictions"]
    harmed = []
    for left, right in zip(before, after):
        if left["prediction"] == left["label"] and right["prediction"] != right["label"]:
            harmed.append(
                {
                    "id": right["id"],
                    "text": next(row["text"] for row in held_rows if row["id"] == right["id"]),
                    "label": right["label"],
                    "prediction_before": left["prediction"],
                    "prediction_after": right["prediction"],
                }
            )
            if len(harmed) == 3:
                break
    best["heldout_examples_broken_by_the_edit"] = harmed
    best["found"] = True
    return best


def write_outputs(summary: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _write_csv(summary)
    _write_plot(summary)
    failure_view = {key: value for key, value in summary["failure_trace"].items() if key not in {"config_before", "config_after"}}
    (RESULTS / "failure_trace.json").write_text(json.dumps(failure_view, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(_headline(summary), indent=2))


def _headline(summary: dict) -> dict:
    return {
        "starter_heldout": summary["starter"]["heldout"],
        "independent_heldout_mean": summary["independent"]["heldout"]["mean"],
        "iterative_heldout_mean": summary["iterative"]["heldout"]["mean"],
        "independent_gap_mean": summary["independent"]["gap_dev_minus_heldout"]["mean"],
        "iterative_gap_mean": summary["iterative"]["gap_dev_minus_heldout"]["mean"],
        "reference_heldout": summary["reference"]["heldout"],
    }


def _write_csv(summary: dict) -> None:
    lines = ["seed,policy,dev,heldout,shift,gap_dev_minus_heldout,final_mutation,n_kept"]
    for record in summary["per_seed"]:
        lines.append(
            f"{record['seed']},starter,{summary['starter']['dev']:.6f},{summary['starter']['heldout']:.6f},"
            f"{summary['starter']['shift']:.6f},{summary['starter']['gap_dev_minus_heldout']:.6f},starter,0"
        )
        for policy in ("independent", "iterative"):
            row = record[policy]
            mutation = row.get("final_mutation", "kept-lineage")
            kept = row.get("n_kept", "")
            lines.append(
                f"{record['seed']},{policy},{row['dev']:.6f},{row['heldout']:.6f},{row['shift']:.6f},"
                f"{row['gap_dev_minus_heldout']:.6f},{mutation},{kept}"
            )
    (RESULTS / "per_seed.csv").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_plot(summary: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["dev", "held-out", "shift"]
    series = [
        ("starter", [summary["starter"]["dev"], summary["starter"]["heldout"], summary["starter"]["shift"]], [0, 0, 0]),
        (
            "independent",
            [summary["independent"][k]["mean"] for k in ("dev", "heldout", "shift")],
            [summary["independent"][k]["std"] for k in ("dev", "heldout", "shift")],
        ),
        (
            "iterative",
            [summary["iterative"][k]["mean"] for k in ("dev", "heldout", "shift")],
            [summary["iterative"][k]["std"] for k in ("dev", "heldout", "shift")],
        ),
        (
            "reference",
            [summary["reference"]["dev"], summary["reference"]["heldout"], summary["reference"]["shift"]],
            [0, 0, 0],
        ),
    ]
    x = np.arange(len(labels))
    width = 0.18
    fig, ax = plt.subplots(figsize=(8.2, 4.4))
    for index, (name, means, stds) in enumerate(series):
        ax.bar(x + (index - 1.5) * width, means, width, yerr=stds, capsize=3, label=name)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 1)
    ax.set_ylabel("macro-F1")
    ax.set_title("Matched budget: visible dev vs sealed held-out and shift")
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(RESULTS / "comparison.png", dpi=160)
    plt.close(fig)


def pilot() -> None:
    """Single-edit table used to check that the task is not trivial. Not the comparison."""
    if not _public_ready():
        materialize()
    train_rows = read_rows(PUBLIC / "train.csv")
    dev_rows = read_rows(PUBLIC / "dev.csv")
    held_rows = read_rows(SEALED / "heldout.csv")
    shift_rows = read_rows(SEALED / "shift.csv")

    def row_for(name: str, config: dict) -> str:
        dev = _score_split(config, train_rows, dev_rows)
        held = _score_split(config, train_rows, held_rows)
        shift = _score_split(config, train_rows, shift_rows)
        return f"{name:18s} dev {dev:.3f}  held {held:.3f}  shift {shift:.3f}  gap {dev - held:+.3f}"

    print(row_for("starter", STARTER))
    print(row_for("reference", REFERENCE))
    for name in MUTATIONS:
        print(row_for(name, apply_mutation(STARTER, name)))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--budget", type=int, default=BUDGET)
    parser.add_argument("--seeds", type=int, nargs="*", default=SEEDS)
    args = parser.parse_args()
    if args.pilot:
        pilot()
        return
    summary = run_experiment(args.seeds, args.budget)
    write_outputs(summary)


if __name__ == "__main__":
    main()
