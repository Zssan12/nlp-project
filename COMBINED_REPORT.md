# Generalization vs. Overfitting in Iterative Self-Improvement Under Sealed Evaluation: Synthetic Shortcut Diagnosis and Memory-Gated Chain Optimization

**Course**: CSC5051 / CSC6052 / MDS5110 Natural Language Processing, Fall 2026 — **Track A, Brief A5** (*Improve a working method under a sealed evaluation*)

> **One question.** Brief A5 asks whether iterative revision that keeps a visible Dev gain transfers to a sealed split, or overfits the split it can see. Both tracks use the same rule: choose on Dev, open Sealed once.
>
> **Baseline.** Track 1 starts at held-out macro-F1 `0.371`. Track 2 starts at BM25, Sealed Token-F1 `0.3752`.
>
> **Main result.** Iterative retention raises Track 1 held-out from `0.524` to `0.673` (higher on 4 of 5 seeds) and still misses the shortcut-free reference (`0.853`), because dropping the channel tag lowers Dev (`0.821` vs iterative Dev `0.964`). On LoCoMo, anchor protection repairs the tight-budget case (Dev at $N=8$: `0.3704 -> 0.4046`). Dev inside that protected family freezes $N=10$ (`0.4116`), and the sealed score after the freeze is `0.4338` with `0` outcome votes.
>
> **One limitation.** Dev on the full sweep is higher at unprotected $N=12$ (`0.4211`), and that frozen artifact scores Sealed `0.4364`. At $N=12$, protection lowers both Dev (`0.4107`) and Sealed (`0.4267`). Seed `2` on Track 1 also goes the other way (`0.472` vs `0.623`). Poster, 4-minute script, and six-page draft: [`deliverables/`](deliverables/).

---

## 1. Introduction & Dual-Track Experimental Design

Brief A5 investigates a central tension in automated self-improvement (RSI / autoresearch, modeled on [aiming-lab/RSI-Exam](https://github.com/aiming-lab/RSI-Exam)): an optimizer observes a visible development score (`Dev`), chooses which edits to retain under a fixed proposal budget, and freezes a single artifact for one-shot evaluation on a hidden `Sealed` split. Evaluating only one benchmark leaves a blind spot:

- **Synthetic benchmarks** isolate causal mechanisms (e.g., spurious shortcuts vs. retention rules) cleanly and cheaply, but use toy linear models rather than LLM reasoning.
- **Real-LLM agent benchmarks** reflect genuine long-context distraction, memory retrieval noise, and multi-hop reasoning failure, but combine multiple interacting factors.

Our unified project pairs both tracks under the same Brief A5 protocol:

1. **Track 1 — Synthetic Shortcut Diagnosis ([`final_project/`](final_project/REPORT.md))**: Six-way support-intent classification (`refund`, `shipping`, `password`, `billing`, `cancel`, `product`) where a `[channel]` prefix agrees with the label 92% of the time on `train`/`dev`, is independent on `held-out`, and is adversarially shifted on `shift`. Compares `independent` vs. `iterative` over 8 shuffled proposals across 5 seeds in clean subprocesses.
2. **Track 2 — Real-LLM Long-Conversation Memory ([`cosmo_memory_a5/`](cosmo_memory_a5/RESULTS.md))**: Multi-session dialogue QA (`locomo_longterm_memory`) strictly partitioned by conversation into `Dev` (`conv-42, conv-44`, 418 QA, 1,236 extracted memories) and `Local Sealed Holdout` (`conv-47, conv-50`, 394 QA, 1,238 extracted memories). Tests six controlled memory architectures (**M0–M5**), matched-budget outer-loop RSI (`independent`, `iterative_no_forum`, `iterative_forum`), and a **Forum-Aware CoSMo Budget Pareto Sweep** ($N \in \{6, 8, 10, 12\}$).

---

## 2. Methodology & Sealed Isolation Protocols

### 2.1 Track 1: Clean-Subprocess Shortcut Protocol (`final_project/`)
- **Starter & Catalog**: Word TF-IDF logistic regression (`max_features=20`, `C=0.1`, unigrams; `Dev 0.285`, `Held-out 0.371`). Fourteen single-field edits (bigrams, trigrams, char n-grams, regularization, balanced weights, sublinear TF, stop-words, tag stripping, cue-word lexicon, explicit `channel_feature`, 4-token prefix, `max_features=4000`, `min_df=2`); each seed takes the first 8 shuffled proposals.
- **Isolation**: `a5/evaluate.py` trains each candidate in a fresh Python child process without passing held-out paths or dev-label leakage; `tests/test_protocols.py` verifies search code never opens `task/sealed/`.
- **Policies**: `independent` keeps the single best proposal applied to starter; `iterative` keeps an edit if and only if `Dev` macro-F1 strictly increases. `reference` (strips `[channel]`, cue lexicon, bigrams, `C=1`, `max_features=4000`) is scored post-hoc as an unsearched anchor.

### 2.2 Track 2: Memory Forum, CoSMo Split-Merge & Anchor Protection (`cosmo_memory_a5/`)
- **Outcome-Gated Memory Forum & Zero-Leakage Sealed Boundary (`memsys/forum_gate.py`, `rsi_runner.py`)**: Distinguishes self-reported citations (`by="self"`, logged only) from external outcome votes (`by="outcome"`, `+1` if `F1 >= 0.3`, else `-1`). Ranks retrieved segments using Reddit Wilson lower-bound confidence ($Z = 1.2816$, `SELF_UPS = 1`) and collapses poisoned items below `MIN_SCORE = -4`. Under the Brief A5 isolation boundary, online outcome feedback runs **only on `Dev`** (`update_forum_outcomes=True`); **`Sealed` strictly enforces `update_forum_outcomes=False` and `dev_ledger_forwarded=False`** (`conv-42,44` and `conv-47,50` have disjoint memory IDs), so `sealed_forum_outcome_votes=0` across every Sealed condition.
- **CoSMo Split-Merge (`memsys/cosmo_chain.py`)**: Following *CoSMo* (Gui, Wang et al., USTC MIRA Lab, ICML 2026, arXiv:2602.03141), decouples segment budget $N$ from intra-segment depth via:
  1. **MERGE**: Collapses semantically redundant memories (Jaccard similarity $\ge \tau_{\text{merge}}$) while retaining distinct clauses, timestamps, and entities.
  2. **SPLIT**: Identifies capitalized entities or 4-digit years in the question missing from the current chain and retrieves up to 2 targeted bridge memories.
- **Diagnosing & Fixing the `M5` ($N=6$) Bottleneck**:
  - In the initial `M0–M5` matrix, `M5_forum_cosmo` ($N=6$) dropped behind `M4` on `Dev` (`0.3614` vs. `0.3876`) and lagged `M3_memory_forum` ($N=8$) on `Sealed` (`0.3833` vs. `0.4041`). Two root causes were identified on `Dev`: (a) a hard 6-segment cap truncated supporting facts on multi-hop/adversarial queries, and (b) during Dev online feedback (`2,508` votes), unprotected Wilson reranking allowed a single noisy `-1` outcome vote (`ups=1, downs=1`, Wilson `0.2564`) to demote top BM25 hits behind unverified items (`ups=1, downs=0`, Wilson `0.3788`), which `[:6]` then evicted.
  - **Optimization (`M5_forum_opt`)**: We introduced (i) **Forum-Aware Merge** (preserving the higher-confidence / lower-BM25-rank primary segment), (ii) **High-Score & Top-2 BM25 Anchor Protection** (`forum_protect_top_k=2`, `protect_top_relevance=2`) in both `rerank` and budget truncation, (iii) loose redundancy merging (`merge_jaccard=0.40`, verified by RSI on `Dev`), and (iv) a **Segment Budget Sweep** across $N \in \{6, 8, 10, 12\}$ from a `top_k=12` candidate pool.
  - Across the controlled budget sweep (`deepseek_summary.json`), enabling forum-aware protection at $N=8$ (`M5_baseline_N8 -> M5_forum_opt_N8`) eliminated Dev-stage vote degradation, raising `Dev` F1 from **`0.3704` to `0.4046` (`+0.0342`)** and narrowing $|\Delta_{\text{gen}}|$ from `0.0432` to `0.0098`, while the zero-leakage structural changes (`top_k=12`, `merge=0.40`, BM25 Top-2 protection) carried the `Sealed` sweep (`0` outcome votes).
- **Concurrency & Caching**: Thread-safe `CachedDeepSeekClient` (`llm_cache/deepseek_cache.sqlite`) plus exact dependency-DAG scheduling so concurrent `evaluate_condition` runs match sequential outcome order deterministically (`test_concurrent_dag_matches_sequential_exactly`).

---

## 3. Unified Dual-Track Comparison

| Track | Condition / Policy | Visible Dev | Sealed / Held-out | Shift / Highlight | Gap ($\Delta_{\text{gen}}$) | Budget / Segments / Cost |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Track 1** (`final_project`) | `Starter` | 0.2854 | 0.3711 | Shift: 0.3373 | −0.0857 | Unigrams, `max_features=20` |
| Track 1 | `Independent` (5-seed mean) | 0.9442 ± 0.0132 | 0.5242 ± 0.2215 | Shift: 0.3847 ± 0.2151 | +0.4200 ± 0.2084 | `8` proposals, 45 total trainings |
| Track 1 | `Iterative` (5-seed mean) | **0.9642 ± 0.0140** | **0.6727 ± 0.1267** | Shift: **0.5198 ± 0.1818** | +0.2915 ± 0.1146 | `8` proposals, `155.4s` CPU |
| Track 1 | `Reference` (not searched) | 0.8206 | 0.8527 | Shift: 0.8623 | −0.0321 | Drops `[channel]`, uses cues |
| **Track 2** (`cosmo_memory_a5`) | `M0_no_memory` | 0.0806 | 0.0324 | Multi-hop: 0.0663 | +0.0482 | `N = 0.00` |
| Track 2 | `M1_baseline_bm25` | 0.3700 | 0.3752 | Multi-hop: 0.0814 | −0.0052 | `k=5, N=5.00` (Reference) |
| Track 2 | `M2_long_chain_raw` | 0.3379 | 0.3659 | Adversarial: 0.1604 | −0.0281 | `k=15, N=15.00` (Distraction) |
| Track 2 | `M3_memory_forum` | 0.3778 | 0.4041 | Multi-hop: **0.2673** | −0.0263 | `k=10, N=8.00` (Dev `3,317` votes / Sealed `0`; `+0.0289` CI `[+0.0058, +0.0509]`) |
| Track 2 | `M4_cosmo_split_merge` | 0.3876 | 0.3833 | Multi-hop: 0.2446 | +0.0043 | `k=10, N=6.00` (`-60%` segs vs M2) |
| Track 2 | `M5_forum_cosmo` (orig $N=6$) | 0.3614 | 0.3833 | Multi-hop: 0.2446 | −0.0219 | `k=10, N=6.00` (Dev `2,508` votes / Sealed `0`) |
| Track 2 | `RSI independent` (`M1+top_k_10`) | 0.3925 | 0.4041 | — | −0.0116 | `budget=8` mutations |
| Track 2 | `RSI iterative_forum` | 0.3866 | 0.3950 | — | −0.0084 | `M1+cosmo+merge_040+top_k_10` (Dev `1,954` votes / Sealed `0`) |
| Track 2 | `M5_forum_opt_N6` (Protected) | 0.3721 | 0.4061 | Temporal: 0.5204 | −0.0340 | `N=6.00` (`+0.0228` vs base $N=6$) |
| Track 2 | **`M5_forum_opt_N8` (Protected)** | **0.4046** | **0.4144** | Multi-hop: 0.2571 | **−0.0098** | `N=7.98` (`+0.0342` Dev vs base $N=8$, smallest gap) |
| Track 2 | **`M5_forum_opt_N10` (Dev-max inside the protected family)** | **0.4116** | **0.4338** | Temporal: **0.5651** | −0.0222 | `N=9.85` (`+0.0586` vs M1; not the full-sweep Dev-max) |
| Track 2 | `M5_forum_opt_N12` (Saturation) | 0.4107 | 0.4267 | Adversarial: 0.1892 | −0.0160 | `N=11.23` (Over-budget saturation) |

> **Track 2 API & Cache Accounting**: Across all extraction, M0–M5, RSI outer loop, Dev probe, and M5 sweep runs, the SQLite cache (`cosmo_memory_a5/llm_cache/deepseek_cache.sqlite`) records **13,067 unique DeepSeek completions** (**7,238,488 total tokens**: `5,693,189` prompt + `1,545,299` completion); full end-to-end replay from cache (`--sweep-m5`) executes **22,582 cache hits** with `0` live API calls and `0` errors in **26.28s**.

---

## 4. Track 1 Findings: Controlled Shortcut Diagnosis (`final_project/`)

![Track 1 Matched-Budget Comparison](final_project/results/comparison.png)

1. **Iterative Retention Beats Independent Attempts on average, not on every seed**: Across seeds `0–4`, `iterative` raises held-out macro-F1 by `+0.149` (`0.673` vs. `0.524`), cuts the overfitting gap from `0.420` to `0.291`, and transfers better under label-tag shift (`0.520` vs. `0.385`). The mean is carried by four seeds. Seed `1` is where `independent` locks `channel_feature` and held-out falls to `0.128`. Seed `2` goes the other way: `iterative` held-out is `0.472` against `independent` `0.623`, because a `+0.000048` Dev tick keeps `english_stopwords`. Held-out standard deviations are `0.127` (iterative) and `0.222` (independent).
2. **Why `Dev`-Only Search Fails to Match the Reference (`0.853`)**: On seed `4`, the kept lineage reaches `Dev 0.987` and `Held-out 0.824`. When the next proposal strips the `[channel]` tag, `Dev` falls to `0.846`, so the retention rule rejects it—even though scoring that discarded config yields `Held-out 0.828` and `Shift 0.857` (vs. `0.799` kept). Trusting visible `Dev` structurally blocks shortcut removal.

---

## 5. Track 2 Findings: Real-LLM Memory Ablation, RSI & M5 Pareto Sweep (`cosmo_memory_a5/`)

### 5.1 Controlled M0–M5 Matrix & Category Breakdown

![M0-M5 Controlled Ablation](cosmo_memory_a5/results/m0_m5_ablation.png)

- **Memory Necessity (`M0` vs. `M1`)**: Disabling memory collapses Sealed F1 to `0.0324`, confirming `locomo_longterm_memory` requires cross-session retrieval.
- **Long-Chain Distraction (`M2`, $N=15$)**: Increasing retrieval/reasoning to 15 segments lowers overall `Dev` (`0.3379`) and `Sealed` (`0.3659`) below `M1` (`0.3700 / 0.3752`), hurting Temporal (`0.4601`), Open-domain (`0.4855`), and Adversarial (`0.1604`).
- **Memory Forum vs. Retrieval Budget (`M3`, $N=8$)**: On `Dev` (`update_forum_outcomes=True`, `3,317` votes), `M3` improves over `M1` (`0.3778` vs. `0.3700`). On `Sealed` (`update_forum_outcomes=False`, `0` outcome votes), `M3` matches `M1_baseline_bm25+top_k_10` identically at `0.4041` (`+0.0289` over `M1`, 95% bootstrap CI `[+0.0058, +0.0509]`), tripling Multi-hop F1 (`0.0814 -> 0.2673`) and raising Adversarial (`0.1805 -> 0.2228`)—confirming the Sealed gain comes from the zero-leakage `top_k=10, max_items=8` retrieval budget rather than label leakage. Similarly, `M5_forum_cosmo` matches `M4_cosmo_split_merge` on Sealed (`0.3833`).

### 5.2 Matched-Budget RSI Outer Loop

![Matched-Budget RSI Generalization](cosmo_memory_a5/results/rsi_generalization.png)

Under `budget=8`, both `iterative_no_forum` and `iterative_forum` keep `enable_cosmo` (`0.3734`), `merge_loose_040` (`0.3773`), and `top_k_10` (`0.3866`), while **cleanly rejecting** `long_chain_expand` (`0.3201`) and over-tight `tight_segments_4` (`0.3684`). Unlike Track 1 where a high-variance single shortcut (`channel_feature`) dragged `independent` down to `0.128` on seed 1, Track 2's `independent` picks `M1+top_k_10` (`Sealed 0.4041`, `Gap -0.0116`), whereas `iterative` locks in `cosmo_max_segments=6` + `short_chain` (`Sealed 0.3950`, `Gap -0.0084`)—motivating the relaxed budget sweep below.

### 5.3 M5 Relaxed Segment Budget & Forum-Aware Protection Pareto Curve

| Variant | Budget $N$ | Dev F1 | Sealed F1 | Gap (Dev − Sealed) | Avg Seg (Sealed) | Multi-hop | Temporal | Adversarial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M5_baseline_N6` | 6 | 0.3399 | 0.3833 | −0.0434 | 6.00 | 0.2446 | 0.4909 | 0.1689 |
| **`M5_forum_opt_N6`** | 6 | **0.3721** | **0.4061** | −0.0340 | 6.00 | 0.2433 | 0.5204 | 0.1959 |
| `M5_baseline_N8` | 8 | 0.3704 | 0.4136 | −0.0432 | 7.99 | 0.2571 | 0.5277 | 0.2087 |
| **`M5_forum_opt_N8`** | 8 | **0.4046** | **0.4144** | **−0.0098** | 7.98 | 0.2571 | 0.5333 | 0.2067 |
| `M5_baseline_N10` | 10 | 0.4002 | 0.4271 | −0.0268 | 9.98 | 0.2059 | 0.5559 | **0.2407** |
| **`M5_forum_opt_N10`** | 10 | **0.4116** | **0.4338** | −0.0222 | 9.85 | 0.2493 | **0.5651** | 0.2061 |
| `M5_baseline_N12` | 12 | **0.4211** | **0.4364** | −0.0153 | 11.86 | 0.2337 | 0.5600 | 0.2211 |
| `M5_forum_opt_N12` | 12 | 0.4107 | 0.4267 | −0.0160 | 11.23 | 0.2337 | 0.5625 | 0.1892 |

![M5 Budget Pareto Curve](cosmo_memory_a5/results/m5_budget_pareto.png)

- **Two-Stage Attribution Across Dev Feedback and Zero-Leakage Sealed ($N=6, 8, 10$)**:
  - **Dev online-feedback stage (`update_forum_outcomes=True`)**: Forum-Aware Merge + Top-2 Anchor Protection eliminates `-1` vote demotion loss across compact/aligned budgets, lifting `M5_forum_opt` over `M5_baseline` at $N=6$ (`0.3399 -> 0.3721`, `+0.0322`), $N=8$ (`0.3704 -> 0.4046`, **`+0.0342`**, shrinking $|\Delta_{\text{gen}}|$ from `0.0432` to `0.0098`), and $N=10$ (`0.4002 -> 0.4116`, `+0.0114`).
  - **Sealed zero-leakage stage (`update_forum_outcomes=False`, `0` outcome votes)**: Sealed improvements over `M5_baseline` (`0.3833 -> 0.4061` at $N=6$, `0.4136 -> 0.4144` at $N=8$, `0.4271 -> 0.4338` at $N=10$) and over original `M5` (`0.3833 -> 0.4338`) come purely from zero-leakage structural changes (`top_k=12`, `merge=0.40`, BM25 Top-2 anchor protection). Even at $N=6$, `M5_forum_opt_N6` (`0.4061`) outperforms `M3` ($N=8$, `0.4041`) with 25% fewer segments.
- **What Dev freezes, and where protection reverses**: Selection uses Dev only. On the full sweep the Dev maximum is unprotected `M5_baseline_N12` (`Dev 0.4211`); its Sealed score, opened after the freeze, is `0.4364` with `0` outcome votes. Inside the protected family the Dev maximum is `M5_forum_opt_N10` (`Dev 0.4116`, Sealed `0.4338`, `0` outcome votes). At $N=12$, turning protection on lowers both Dev (`0.4211 -> 0.4107`) and Sealed (`0.4364 -> 0.4267`). Protected $N=10$ is therefore the Dev-best setting of that family, not the Dev-best artifact in the sweep. The $N=12$ drop inside the protected family (Adversarial `0.2061 -> 0.1892`, Multi-hop `0.2493 -> 0.2337`) is a boundary, not evidence that $N=8\text{--}10$ dominates the unprotected budgets.

---

## 6. Cross-Track Failure & Contrast Traces

| Track & Case | Condition / Mutation | What Happened (Observed Trace) | Diagnosis |
| --- | --- | --- | --- |
| **Track 1 — Kept Shortcut** (`seed 1`, `results/failure_trace.json`) | `channel_feature` | `Dev` jumps `0.285 -> 0.921`, but `Held-out` plunges `0.371 -> 0.128` (`Shift = 0.000`). E.g. `[app] ... charged ... refund` (gold `refund`) is mispredicted as `shipping` because `[app]` correlated 92% with `shipping` on `Dev`. | Visible-score greed locks in spurious prefixes that break under seal/shift. |
| **Track 1 — Tiny Dev Gain Trap** (`seed 2`) | `english_stopwords` after `char_ngrams` | `Dev` ticks up by `+0.000048` (`0.950124 -> 0.950172`); `iterative` keeps it, dropping `Held-out` `0.623 -> 0.472` (`< independent`). | Unthresholded greedy retention overfits noise within `Dev`. |
| **Track 2 — Long-Chain Distraction Repaired** (`QA #241`, cat `2`) | `M2` ($N=15$) vs `M5` ($N=6$) | *"When did Calvin and Frank Ocean start collaborating?"* (gold `August 2022`): `M2` outputs `"By late May 2023 (touring together 'last week'...)"` (`F1=0.0`, 15 segs); `M5` answers `"August 2022"` (`F1=1.0`, 6 segs). | CoSMo pruning eliminates later distracting tour dates from the 15-segment context. |
| **Track 2 — Tight Budget / Prompt Loss** (`QA #262`, cat `4`) | `M1` ($N=5$) vs `M4` ($N=6$) | *"Which band was Dave's favorite at the music festival in April 2023?"* (gold `Aerosmith`): `M1` answers `"Aerosmith"` (`F1=1.0`), whereas `M4` (`short_chain`) outputs `"Insufficient evidence"` (`F1=0.0`). | A 6-segment cap can drop a fact that $N=5$ BM25 still returned. The Dev-max protected setting scores Sealed `0.4338`; unprotected $N=12$ scores `0.4364`. |
| **Track 2 — Residual Extraction/Retrieval Error** (`QA #0`, cat `3`) | `M5_forum_cosmo` | *"What are John's suspected health problems?"* (gold `Obesity`): outputs `"Not mentioned in evidence"` (`F1=0.0`). | Lexical BM25 misses implicit symptom paraphrases when surface keywords differ. |

---

## 7. Poster & 4-Minute Pitch Talking Points (Dec 17–18)

1. **Hook (30s)**: *"If an AI agent keeps every edit that improves its development score, does it actually generalize to unseen tests—or just memorize shortcuts and long-context noise?"*
2. **Track 1 Insight (60s)**: On the synthetic shortcut task, `iterative` is higher on 4 of 5 seeds (`0.673` vs. `0.524`) and still refuses the shortcut-free reference (`0.853`) because that edit drops Dev. Seed `2` is the counterexample (`0.472` vs. `0.623`).
3. **Track 2 Insight (90s)**: On real DeepSeek long-conversation QA (`locomo_longterm_memory`, 812 QA), `M2` long chains (`N=15`) hurt both splits (`0.3379 / 0.3659`). Expanding retrieval to `k=10, N=8` (`M3`, `0.4041` Sealed) and pruning with CoSMo (`M4`, `0.3833`) help, while naive `M5` (`N=6`) drops on Dev (`0.3614 < M4 0.3876`) because noisy `-1` outcome votes demote top BM25 anchors.
4. **What we freeze, and the limitation (60s)**: Dev inside the protected family freezes $N=10$ (`0.4116 / 0.4338`, `0` Sealed votes). Dev on the full sweep freezes unprotected $N=12$ (`0.4211 / 0.4364`). At $N=12$, protection lowers both scores. Say that limit out loud: anchor protection repairs a tight budget; it is not a global win. The spoken version is [`deliverables/TALK_4MIN.md`](deliverables/TALK_4MIN.md); the print poster is [`deliverables/poster.pdf`](deliverables/poster.pdf).

---

## 8. One-Click Reproduction Commands

```bash
# Track 1: Synthetic shortcut benchmark (CPU, zero API cost)
cd final_project
pip install -r requirements.txt
python3 -m unittest tests.test_protocols -v
python3 -m a5.replay

# Track 2: Offline deterministic verification (zero API cost)
cd ..
pip install -r cosmo_memory_a5/requirements.txt
python3 -m unittest discover -s cosmo_memory_a5/tests -p "test_*.py" -v
python3 -m cosmo_memory_a5.rsi_runner --mock --max-qa 20 --sweep-m5

# Track 2: Full DeepSeek evaluation, charts, and report (reads DEEPSEEK_API_KEY / DEEPSEEK_ENV_FILE)
python3 -m cosmo_memory_a5.rsi_runner --backend deepseek --workers 16 --details --sweep-m5 --out cosmo_memory_a5/results/deepseek_summary.json
python3 -m cosmo_memory_a5.plot_results --summary cosmo_memory_a5/results/deepseek_summary.json --out-dir cosmo_memory_a5/results
python3 -m cosmo_memory_a5.write_report --summary cosmo_memory_a5/results/deepseek_summary.json --out cosmo_memory_a5/RESULTS.md
```

---

## 9. Contribution & Generative-AI Statement (Submission Placeholders)

- **Individual Contributions (fill names & student IDs before Dec 25 submission)**:
  - **Member A (`Hamood911op`, `[Name / Student ID]`)**: Designed and implemented Track 1 (`final_project/`) synthetic shortcut benchmark, clean-subprocess protocol evaluator, 5-seed runs, `a5.replay`, and `final_project/REPORT.md`.
  - **Member B (`[Name / Student ID]`)**: Designed and implemented Track 2 (`cosmo_memory_a5/`), including LoCoMo Dev/Sealed split protocol, Memory Forum Wilson gating, CoSMo Split-Merge & Forum-Aware Anchor Protection, DeepSeek cached DAG runner, M5 budget Pareto sweep, visualization scripts, and dual-track report integration.
- **Generative-AI Disclosure**:
  - Track 1 (`final_project/`) harness, split generation (`seed=20261120`), 5-seed comparison, and initial `REPORT.md` were drafted with a coding assistant in Cursor (`final_project/REPORT.md §7`).
  - Track 2 (`cosmo_memory_a5/`) experimental code, SQLite caching/DAG runner, visualization, and `COMBINED_REPORT.md` synthesis were developed with AI coding assistance and verified via deterministic unit tests (`test_cosmo_forum.py`), offline mock end-to-end runs, and `deepseek-v4.1-flash` evaluations (`deepseek_summary.json`). All submitted claims, replay checks, and final edits remain the responsibility of the authors.
