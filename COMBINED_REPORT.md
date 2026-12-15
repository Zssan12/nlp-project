# When does keeping a better edit backfire?

[Paper](deliverables/report.pdf) · [Poster](deliverables/poster.pdf) · [Talk](deliverables/TALK_4MIN.md) · [Reproduction](README.md)

A support ticket mentions a refund. The model predicts shipping because of an app tag. If removing the tag costs fourteen points on the visible split, should the search keep it?

## One rule, two outcomes

Both policies see the same eight proposals in the same order. Independent search tries each on the starter. Iterative search applies each to its current configuration and keeps strict Dev improvements. They choose on Dev before scoring the resulting configurations on local held-out data. We match proposals, not tokens or wall time.

| Task and metric | Policy | Dev | Held-out | Dev − held-out |
| --- | --- | ---: | ---: | ---: |
| Support intent, macro F1 | Starter | 0.285 | 0.371 | −0.086 |
| | Independent | 0.944 | 0.524 ± 0.222 | +0.420 |
| | Iterative | 0.964 | **0.673 ± 0.127** | +0.291 |
| LoCoMo, token F1 | BM25 starter | 0.3700 | 0.3752 | −0.0052 |
| | Independent | 0.3925 | **0.4041** | −0.0116 |
| | Iterative, with or without a shared Dev ledger | 0.3866 | 0.3950 | −0.0084 |

## What the ticket classifier gave up

The [six-way CPU benchmark](final_project/REPORT.md) pairs channel and intent 92% of the time on train and Dev. They are independent on held-out and systematically mismatched on Shift. The 20-feature TF–IDF starter and all candidates run in separate scoring processes. The [saved histories](final_project/results/summary.json) record 45 distinct fits in 155 seconds of search, with no API calls.

On seed 4, the final proposal changes just one setting: strip the channel. Only Dev is visible at decision time.

| Seed 4 | Dev | Held-out | Shift |
| --- | ---: | ---: | ---: |
| Kept | 0.987 | 0.824 | 0.799 |
| Remove tag (rejected; scored afterwards) | 0.846 | 0.828 | 0.857 |

A different [reference configuration](final_project/a5/space.py) scores 0.853 on held-out. It changes regularization and features too. It was never a search proposal.

Iteration wins on four of five [paired seeds](final_project/results/per_seed.csv). Mean gain: 0.149; median: 0.072. Seed 1 contributes 76% of the summed differences because independent search picks the [channel feature](final_project/results/failure_trace.json) and falls to 0.128. On seed 2 a stop-word edit gains 0.000048 on Dev and loses 0.151 on held-out. The ± values above are sample standard deviations, not confidence intervals.

## Why the dialogue result reverses

The [LoCoMo run](cosmo_memory_a5/results/deepseek_summary.json) uses deepseek-v4.1-flash with reasoning effort none. Dev indices 0 and 1 cover conversations 42 and 44 (418 questions); local Sealed indices 2 and 3 cover 47 and 50 (394). Scores average normalized token F1 over questions.

The [six systems and eight-step histories](cosmo_memory_a5/RESULTS.md) answer different questions. M0 removes memory. M1 retrieves five BM25 hits; M2 supplies fifteen with a long prompt. M3 uses MemoryForumLedger to rank memories by Wilson confidence. M4 uses CoSMo-style split–merge to combine overlaps and retrieve missing anchors. M5 combines both. Dev can update the ledger from answer quality. Sealed receives no Dev ledger and makes no outcome updates. On Sealed, M3 ties the independent ten-hit control (0.4041), and M4 ties M5 (0.3833). Neither tie demonstrates a benefit from voting.

The RSI search starts at M1. Both iterative policies reject the forum edit, keep compression, lower the merge threshold and finally expand retrieval to ten. Dev improves at each step, yet the independent ten-hit edit alone is better. It can send eight segments to the reader. The iterative path still caps the compressed evidence at six. None of the eight edits relaxes that cap.

## A separate test of the cap

In Sealed QA 241 the long prompt confuses a tour date with the start of a collaboration; M5 gives the correct August 2022 answer. In QA 262, M4 abstains where M1 answers Aerosmith. The prompts also differ. These examples motivate checking both extremes, but do not isolate a cause.

The [M5 sweep](cosmo_memory_a5/rsi_runner.py) retrieves twelve candidates and compares two variants at each cap. The protected version reserves the top two BM25 hits, changes merge priority and reduces the overlap threshold from 0.55 to 0.40. The differences measure this bundle.

![Same-budget changes in token F1](cosmo_memory_a5/results/m5_budget_pareto.png)

At eight, the largest Dev gain (+0.0342) barely transfers (+0.0008). At twelve, both differences reverse (−0.0104 Dev, −0.0097 Sealed). Ranked by Dev alone, unprotected N=12 leads overall (0.4211 Dev, 0.4364 Sealed); protected N=10 leads its family (0.4116, 0.4338). The Sealed scores describe those rows. They do not choose them.

Every grid row was evaluated on both splits. This is retrospective analysis, separate from the eight-edit comparison. Zero Sealed outcome votes across 17 conditions measure feedback, not access count. The recorded replay used 22,582 cache hits; this excludes the cost of generating the original responses. With one proposal order and two conversations per split, confirmation needs fresh conversations.

## Contributions and AI use

- **Xinyang Zhai (翟鑫扬, 226040195, 40%)** (`226040195@link.cuhk.edu.cn`): dialogue memory pipeline (MemoryForumLedger and CoSMo split–merge), matched-budget RSI runner, M5 budget sweep, and core experiment analysis.
- **Ziqi Gong (宫梓棋, 226040234, 30%)** (`226040234@link.cuhk.edu.cn`): support-ticket intent benchmark, subprocess isolation harness, five-seed evaluation, and offline replay.
- **Jinzhe Zhang (张锦哲, 226040204, 30%)** (`226040204@link.cuhk.edu.cn`): failure-trace auditing, cross-task synthesis, visualizations, poster design, interactive replay demo, and final report writing.

AI tools assisted with boilerplate code, synthetic data templates, figures, and writing; all experimental designs, split boundaries, and claims were verified via unit tests and offline replay by the authors. The [course report](deliverables/report.tex) includes full references and disclosure.
