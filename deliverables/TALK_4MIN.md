# 4-minute pitch — Brief A5

说给自己听的一句：看得见的分数涨了就留下。玩具任务上这能涨分，但会把捷径焊死；长对话里，预算紧的时候一次差评会把有用的记忆挤掉，锚点保护能补上；预算放开以后，保护反而更差。按 Dev 选点，把没选上的那一档当着评委说出来。

现场用英文。下面约 500 词，按 130 词/分钟，留十几秒停顿。数字来自 `final_project/results/summary.json` 和 `cosmo_memory_a5/results/deepseek_summary.json`。

## 0:00 Question

Brief A5 asks one question. If a method keeps every change that raises its visible development score, does that revision transfer to hidden data, or does it overfit the split it can see?

We answer it twice, with one rule. Choose on Dev. Open the sealed split once. Do not go back.

## 0:20 Baseline

First instrument: six-way support-intent classification. The starter is a small TF-IDF classifier. Held-out macro-F1 is 0.371. Messages begin with a channel tag. On the data the search can see, that tag agrees with the label 92 percent of the time. On the hidden messages, it does not.

Second instrument: long-conversation QA, LoCoMo. The baseline is BM25 with five memories. Sealed token-F1 is 0.375. Dev is conversations 42 and 44, 418 questions. Sealed is conversations 47 and 50, 394 questions. Outcome votes run on Dev only. Every sealed condition has zero outcome votes.

## 1:05 Main result

Same budget on the synthetic task: eight proposals. Independent search reaches Dev 0.944 and held-out 0.524. Iterative search keeps an edit only when Dev goes up. Held-out rises to 0.673. It is higher on four of the five seeds.

It still misses the reference that drops the channel tag. That reference scores 0.853 on held-out. Its Dev is 0.821, below the iterative Dev of 0.964, so the keep rule throws it away. The visible score blocks the edit that would have generalized.

The mean hides a loss. On seed 2, Dev ticks up by less than one ten-thousandth, the search keeps a stop-word edit, and held-out falls from 0.623 to 0.472. Held-out standard deviations are 0.13 for iterative and 0.22 for independent. The direction is consistent on four seeds. The size is noisy.

We then move the same keep rule into the memory system. A chain of fifteen segments is worse than BM25 on both splits: Dev 0.338 against 0.370, Sealed 0.366 against 0.375. The outer loop rejects that expansion. When the budget is tight, one down-vote on Dev can push a useful BM25 memory off the list. We pin the top two BM25 anchors and merge only the looser duplicates. At eight segments, Dev rises from 0.370 to 0.405. Sealed stays at zero outcome votes, so that Dev repair is not label leakage.

## 2:45 What Dev freezes

Inside the protected family, Dev is highest at ten segments: 0.412. The sealed score, opened after the freeze, is 0.434.

Across the whole sweep, Dev is higher with protection off, at twelve segments: 0.421. That frozen artifact scores 0.436 on Sealed. We did not choose either setting by looking at Sealed.

## 3:25 One limitation

At twelve segments, turning protection on lowers both numbers: Dev to 0.411, Sealed to 0.427. Anchor protection repairs a tight budget. It is not the best artifact in the sweep.

So the claim is narrow. Keeping visible gains transfers better than one independent edit, until the edit that would generalize hurts the visible score. On real memory, the same failure shows up as a dropped anchor, and the fix reverses once the budget is large enough to keep that anchor anyway.

## If they ask

- Track 1 reference is not a searched result. It is an anchor scored after the search.
- N=10 at 0.434 is the Dev maximum only inside the protected family.
- N=12 unprotected at 0.436 is the Dev maximum of the full sweep.
- Names and student IDs are still blank on the poster and the report.
