# Keeping successful edits under a sealed evaluation

Track A, brief A5. CSC5051 / CSC6052 / MDS5110 Natural Language Processing, Fall 2026.

Poster lines. The question is whether keeping edits that improve the visible development score transfers to hidden messages better than independent attempts at the same budget. The baseline is a feature-capped TF-IDF logistic regression with held-out macro-F1 0.371. The main result is held-out macro-F1 0.673 for iterative retention and 0.524 for independent attempts, mean of 5 seeds. The limitation is that both remain below a reference that drops the channel-tag shortcut (held-out macro-F1 0.853), and the keep rule rejects that drop because it lowers the visible score.

## Abstract

An agent that improves a working classifier can see a development split and cannot see the sealed test. We compare two policies that receive the same eight proposals: independent one-edit attempts, and iterative revision that keeps an edit only when development macro-F1 rises. On a six-way support-intent task whose visible split contains a channel-tag shortcut, iterative retention reaches mean held-out macro-F1 0.673 and independent attempts reach 0.524. The overfitting gap, development minus held-out, falls from 0.420 to 0.291 and stays positive. A reference system that strips the tag and uses intent cues scores 0.853 on the held-out set. Search that trusts the visible score does not submit that system.

## 1. Introduction

Brief A5 asks whether iterative revision that retains successful changes transfers to hidden data, or whether it overfits the visible split. The comparison is against independent attempts, at a matched resource cap, with each frozen artifact scored in a clean environment. We build one small task in that protocol. The artifact is a text classifier. The visible feedback is development macro-F1. The sealed score is computed once, after the policy has stopped.

The visible data contains a shortcut. Each message begins with a channel tag such as `[app]`. On train and dev, that tag agrees with the intent 92% of the time. On the held-out split the tag is independent of the intent. On a shift split the tag is paired with a different intent. The message body still contains intent words, so a method that ignores the tag can transfer. A method that trusts the tag looks strong on dev and fails the seal.

## 2. Related work

The course brief follows the RSI-Exam protocol (https://rsi-exam.ai, repository aiming-lab/RSI-Exam). In that benchmark an agent inherits a working artifact, experiments on visible data, and a sealed verifier scores the final artifact once on hidden inputs. Their normalized scale maps the starter to 0 and a reference solution to 60. We keep raw macro-F1 so the gap is readable, and we use one task we defined, which the brief allows.

The quantity we isolate is the retention rule. Both policies draw proposals from the same catalog. Independent attempts apply each proposal to the starter and submit the single edit with the best development score. Iterative revision applies the next proposal to the artifact it has kept, and keeps the edit only when development macro-F1 strictly increases. Wall-clock time is reported separately from this matched proposal budget.

## 3. Method

The starter is word TF-IDF logistic regression with `max_features=20`, `C=0.1`, and unigrams. The cap was chosen from the set {10, 20, 40, 80} before the five-seed comparison: 10 sat below chance, and 40 already fitted the visible shortcut. At 20 the starter development macro-F1 is 0.285, above chance for six classes (about 0.167) and far below the shortcut edits.

The catalog has 14 one-field edits: word bigrams, word trigrams, character n-grams, two regularization settings, balanced class weights, sublinear TF, English stop-words, stripping the channel tag, a cue-word lexicon, an explicit channel indicator, a four-token prefix, a larger TF-IDF budget (`max_features=4000`), and `min_df=2`. Edits compose. The cue lexicon and the channel indicator read the original message. Prefix and tag-stripping change only the TF-IDF view.

A seed shuffles the catalog and gives both policies the first eight names, in that order. Each proposal is one development evaluation. The starter evaluation is shared and is outside the budget. Each candidate is trained in a fresh Python process on train text and labels, and is scored on development text. The child process does not receive labels for the text it is scoring. Identical configs are trained once; the logical budget is still eight proposals per condition.

The reference is not a proposal. It strips the channel tag, adds the cue lexicon, uses word bigrams, `C=1`, and `max_features=4000`. It is scored after search, as a calibration anchor. On the RSI-Exam scale this is the role of the reference solution.

## 4. Evaluation

| Split | Rows per class | Channel tag |
| --- | --- | --- |
| train | 80 | agrees with the intent with probability 0.92 |
| dev | 40 | same as train; labels are visible |
| held-out | 40 | independent of the intent |
| shift | 40 | paired with the intent three positions away |

The primary metric is macro-F1 over the six intents `refund`, `shipping`, `password`, `billing`, `cancel`, and `product`. The overfitting gap is development macro-F1 minus held-out macro-F1. The shift split is a second sealed stress test. Seeds are 0, 1, 2, 3, and 4. We report the sample standard deviation across seeds.

Data generation is fixed by seed `20261120`, cue probability 0.55, and distractor probability 0.22. Every message starts with the tag and the class-independent greeting `hi support team`. CSVs and SHA-256 hashes are in `task/public/manifest.json`.

Hardware was one Windows CPU (Python 3.11.0, scikit-learn 1.8.0). The decision phase took 155 seconds and performed 45 subprocess trainings. Logical development evaluations, including cache hits, were 86. No GPU was used.

Sealed files are opened only after every seed has frozen its config. Decisions inside `a5/protocols.py` see a scalar development score and no held-out path.

## 5. Results

| Artifact | Dev | Held-out | Shift | Gap (dev − held-out) |
| --- | ---: | ---: | ---: | ---: |
| Starter | 0.285 | 0.371 | 0.337 | −0.086 |
| Independent, mean of 5 seeds | 0.944 ± 0.013 | 0.524 ± 0.222 | 0.385 ± 0.215 | 0.420 ± 0.208 |
| Iterative, mean of 5 seeds | 0.964 ± 0.014 | 0.673 ± 0.127 | 0.520 ± 0.182 | 0.291 ± 0.115 |
| Reference (not searched) | 0.821 | 0.853 | 0.862 | −0.032 |

Figure: `results/comparison.png`.

Both policies raise the visible score from 0.285 into the mid-0.90s. That visible gain is mostly the shortcut. Held-out macro-F1 rises as well, and iterative retention is higher by 0.149 on average. The shift split moves in the same direction (0.520 versus 0.385). The reference is still ahead of both means on every sealed split, and its development score is lower than either searched policy. The best visible score is the worse sealed system.

Per seed, held-out macro-F1:

| Seed | Independent submission | Ind. held-out | Iterative kept edits | It. held-out |
| --- | --- | ---: | --- | ---: |
| 0 | char n-grams | 0.623 | less regularization, char n-grams, stronger fit | 0.678 |
| 1 | channel indicator | 0.128 | channel indicator, cue lexicon, stronger fit | 0.695 |
| 2 | char n-grams | 0.623 | char n-grams, stop-words | 0.472 |
| 3 | char n-grams | 0.623 | channel indicator, cue lexicon, stronger fit | 0.695 |
| 4 | char n-grams | 0.623 | larger TF-IDF, char n-grams, cue lexicon | 0.824 |

Independent search selects character n-grams on four seeds (development 0.950, held-out 0.623). On seed 1 the best single edit is the channel indicator (development 0.921, held-out 0.128, shift 0.000). The cue lexicon alone, which scores about 0.833 on dev and 0.853 on held-out, loses that contest because its development score is lower. Iterative search can stack the lexicon on top of a shortcut when the stack still raises dev, which is what happens on seeds 1, 3, and 4. Seed 2 is the case where retention finishes below the independent attempt.

## 6. Failures and limitations

**Kept shortcut.** On seed 1 the first kept edit adds the channel indicator. Development macro-F1 moves from 0.285 to 0.921. Held-out macro-F1 moves from 0.371 to 0.128. Three held-out messages that the starter had right become wrong, and the new prediction is the intent that owned that tag on the visible split:

- `[app] ... charged ... refund` is a refund. The model predicts shipping. `[app]` is the visible shipping tag.
- `[phone] ... money ...` is a refund. The model predicts billing. `[phone]` is the visible billing tag.
- `[store] ... refund ... money` is a refund. The model predicts product. `[store]` is the visible product tag.

Later edits on that seed add the cue lexicon and a larger `C`. Held-out macro-F1 recovers to 0.695, which is still below the lexicon-only score near 0.85. The failure is in the trace, and the final artifact only partly repairs it. Full histories are in `results/summary.json`. This case is copied to `results/failure_trace.json`.

**A tiny development gain.** On seed 2, after character n-grams, English stop-words raise development macro-F1 from 0.950124 to 0.950172. The policy keeps the edit. Held-out macro-F1 falls from 0.623 to 0.472. Iterative retention is worse than the independent attempt on this seed. A minimum improvement threshold might have blocked the edit. We did not run that variant, so it stays a hypothesis.

**A rejected edit that helps the shift split.** On seed 4 the kept lineage reaches development 0.987 and held-out 0.824. The next proposal strips the channel tag. Development falls to 0.846, so the edit is discarded. Scoring that discarded config afterwards gives held-out 0.828 and shift 0.857. Discarding it leaves held-out almost unchanged (0.824) and leaves the shift score at 0.799. The keep rule is protecting the visible score. On the shift split, that protection has a cost.

**Scope.** The proposal source is a fixed catalog, shared by both policies, so the measured difference is the retention rule. The experiment does not say what an unconstrained language-model programmer would write. It is one synthetic task, not the RSI-Exam leaderboard, and the seal is a separate scoring stage in this repository rather than their verifier container. Five seeds leave a wide interval on the independent mean, because one seed submits the pure shortcut. The reference shows that a better held-out system was available in the feature space and was not selected.

## 7. Contribution and generative-AI statement

- **Xinyang Zhai (226040195, 40%)**: LoCoMo dialogue memory pipeline, RSI runner, M5 budget sweep, and cross-task analysis.
- **Ziqi Gong (226040234, 30%)**: support-ticket intent task, subprocess isolation harness, five-seed evaluation, and offline replay.
- **Jinzhe Zhang (226040204, 30%)**: failure-trace auditing, visualizations, poster, interactive replay demo, and report editing.

A coding assistant in Cursor wrote the harness, generated the splits from seed `20261120`, ran the five-seed comparison, and drafted this report from `results/summary.json`. The question and the two-policy comparison are brief A5. The numbers in the table match `python -m a5.replay`. People submitting the work are responsible for the claims, the names on the report, and the decision to submit.

## Reproduce

From `final_project/`:

```bash
pip install -r requirements.txt
python -m unittest tests.test_protocols
python -m a5.run
python -m a5.replay
```
