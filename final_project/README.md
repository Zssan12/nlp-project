# Sealed improvement of a support-intent classifier

Track A, brief A5, for CSC5051 / CSC6052 / MDS5110 Natural Language Processing, Fall 2026.

**Question.** Under a sealed evaluation, does iterative revision that keeps successful development-set changes transfer better than independent attempts at the same budget?

**Headline.** With 8 proposals per condition and 5 seeds, iterative retention reaches mean held-out macro-F1 **0.673** (sample sd 0.127). Independent one-edit attempts reach **0.524** (sample sd 0.222). The starter scores 0.371. A reference that removes the channel-tag shortcut scores 0.853. Both search policies still overfit the visible split.

## What is in this folder

| Path | Role |
| --- | --- |
| `task/public/` | Train and dev text with labels. This is all the search is allowed to fit on. |
| `task/sealed/` | Held-out and shift text. Opened only after every seed has frozen its artifact. |
| `a5/` | Artifact, two search policies, clean-process evaluator, runner, replay. |
| `results/summary.json` | Configs, histories, and scores. |
| `results/comparison.png` | Dev, held-out, and shift for starter, both policies, and the reference. |
| `results/failure_trace.json` | One kept edit that raised dev score and lowered held-out score. |
| `REPORT.md` | Report draft in the course section order. |

## Reproduce

```bash
pip install -r requirements.txt
python -m unittest tests.test_protocols
python -m a5.run
python -m a5.replay
```

Run these commands from `final_project/`. `python -m a5.run` repeats the search. `python -m a5.replay` re-scores the frozen configs in `results/summary.json` and checks them against the saved table. Regenerating the CSVs with the same seed is `python -m a5.data`.

Recorded environment: Python 3.11.0, scikit-learn 1.8.0, NumPy 2.4.3, matplotlib 3.10.8, Windows, one CPU. Decision time was 155 seconds. No GPU was required.

## Team

Add names, student IDs, and course codes here before submission. The course report also needs a contribution statement.
