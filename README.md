# CSC5051 Fall 2026 Final Project — Track A, Brief A5

> **Does Iterative Revision Generalize Under a Sealed Evaluation? A Dual-Track Study Across Synthetic Shortcut Diagnosis and Real-LLM Long-Conversation Memory**

This repository unifies two complementary experimental tracks for **CSC5051 / CSC6052 / MDS5110 Natural Language Processing (Fall 2026), Track A (Brief A5: *Improve a working method under a sealed evaluation*)**:

- **Track 1 — Controlled Synthetic Shortcut Diagnosis ([`final_project/`](final_project/README.md))**: A fast, deterministic CPU benchmark (6-way support-intent classification with a 92% `[channel]` tag shortcut) comparing `independent` one-edit attempts vs. `iterative` retention across 5 random seeds at a matched budget of 8 proposals, evaluated in isolated subprocesses before opening sealed `held-out` and `shift` splits.
- **Track 2 — Real-LLM Long-Conversation Memory & Structural Chain Optimization ([`cosmo_memory_a5/`](cosmo_memory_a5/README.md))**: A realistic multi-session QA benchmark (`locomo_longterm_memory`, Dev `conv-42,44` 418 QA vs. Local Sealed `conv-47,50` 394 QA on `deepseek-v4.1-flash`) evaluating **M0–M5** controlled ablations, **Memory Forum** outcome-gated Wilson ranking (online feedback on Dev only; `0` outcome votes on Sealed), **CoSMo Split-Merge** chain optimization, **Forum-Aware Anchor Protection + Segment Budget Pareto Sweep** ($N \in \{6, 8, 10, 12\}$), and matched-budget **RSI outer-loop** search.

See the unified full analysis in **[`COMBINED_REPORT.md`](COMBINED_REPORT.md)**.

---

## Unified Dual-Track Headline Results

| Track & Benchmark | Best / Key Conditions | Dev Score | Sealed / Held-out | Stress / Shift | Gap ($\Delta_{\text{gen}}$) | Cost / Hardware |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Track 1: Support-Intent** (`macro-F1`, 5 seeds) | Starter | 0.285 | 0.371 | 0.337 | −0.086 | CPU (`155s`, 45 trainings) |
| | Independent Attempts (`budget=8`) | 0.944 ± 0.013 | 0.524 ± 0.222 | 0.385 ± 0.215 | +0.420 ± 0.208 | Matched `8` proposals/seed |
| | Iterative Revision (`budget=8`) | **0.964 ± 0.014** | **0.673 ± 0.127** | **0.520 ± 0.182** | +0.291 ± 0.115 | Matched `8` proposals/seed |
| | Reference (strips `[channel]` shortcut) | 0.821 | 0.853 | 0.862 | −0.032 | Calibration anchor (not searched) |
| **Track 2: LoCoMo QA** (`Token-F1`, `deepseek-v4.1-flash`) | `M0_no_memory` (memory off) | 0.0806 | 0.0324 | — | +0.0482 | 0 segments |
| | `M1_baseline_bm25` ($k=5, N=5$) | 0.3700 | 0.3752 | — | −0.0052 | 5.0 segments |
| | `M2_long_chain_raw` ($k=15, N=15$) | 0.3379 | 0.3659 | — | −0.0281 | 15.0 segments (distraction drop) |
| | `M3_memory_forum` ($k=10, N=8$) | 0.3778 | 0.4041 | — | −0.0263 | 8.0 segs (Dev `3,317` votes / Sealed `0`) |
| | `M4_cosmo_split_merge` ($N=6$) | 0.3876 | 0.3833 | — | +0.0043 | 6.0 segments (`-60%` vs M2) |
| | `M5_forum_cosmo` (baseline $N=6$) | 0.3614 | 0.3833 | — | −0.0219 | Dev `2,508` votes / Sealed `0` |
| | **`M5_forum_opt_N8` (Forum-Aware Protected)** | **0.4046** | **0.4144** | — | **−0.0098** | 7.98 segs (`+0.0342` Dev vs base $N=8$) |
| | **`M5_forum_opt_N10` (Pareto Sweet Spot)** | **0.4116** | **0.4338** | — | −0.0222 | 9.85 segs (`+0.0586` vs M1) |
| | RSI Outer Loop (`iterative_forum`, `budget=8`) | 0.3866 | 0.3950 | — | −0.0084 | Rejects `long_chain_expand` |

### Key Takeaways Across Both Tracks

1. **Visible-Split Gains Can Mislead Sealed Evaluation**: In Track 1, `independent` search exploits the 92% `[channel]` shortcut (`Dev = 0.944`, `Held-out = 0.524`, `Gap = +0.420`), and `iterative` search outperforms it (`Held-out = 0.673`) while still failing to drop the shortcut because doing so reduces visible `Dev` (`0.821 < 0.964`).
2. **Unconstrained Long Chains Hurt Real-LLM Reasoning**: In Track 2, expanding retrieval/reasoning to `M2` ($N=15$) drops both `Dev` (`0.3379 < 0.3700`) and `Sealed` (`0.3659 < 0.3752`), and the matched-budget RSI outer loop explicitly rejects `long_chain_expand` (`Dev 0.3201`).
3. **Separating Dev Online-Feedback Gains from Zero-Leakage Sealed Gains**: Under strict zero-leakage evaluation (`update_forum_outcomes=False`, `dev_ledger_forwarded=False`, `0` outcome votes on Sealed), `M3` (`0.4041` Sealed) matches `M1+top_k_10` via retrieval budget expansion (`k=10, N=8`). During **Dev** online feedback, unprotected Wilson reranking lets single `-1` misses demote top BM25 anchors (`M5_forum_cosmo` Dev `0.3614 < M4 0.3876`); adding **Forum-Aware Split-Merge + Top-2 BM25 Anchor Protection** recovers Dev (`M5_baseline_N8` `0.3704 -> 0.4046`, `+0.0342`, gap `-0.0098`), while its zero-leakage structural settings (`top_k=12`, `merge=0.40`, Top-2 BM25 protection) lift Sealed across $N=6, 8, 10$ (`0.4061`, `0.4144`, `0.4338`) before saturating at `N=12` (`0.4267`).

---

## Repository Structure

```text
nlp-project/
├── COMBINED_REPORT.md               # Unified CSC5051 Brief A5 report (Track 1 + Track 2)
├── README.md                        # This unified entry point
├── final_project/                   # Track 1: Synthetic shortcut diagnostic (teammate Hamood911op)
│   ├── a5/                          #   Clean subprocess evaluator, policies, runner, replay
│   ├── results/                     #   summary.json, comparison.png, failure_trace.json, per_seed.csv
│   ├── task/                        #   public/ and sealed/ splits + manifest hashes
│   ├── tests/test_protocols.py      #   Protocol & sealed-isolation unit tests
│   └── REPORT.md                    #   Track 1 standalone report
├── cosmo_memory_a5/                 # Track 2: LoCoMo + Memory Forum + CoSMo Split-Merge + RSI
│   ├── eval/                        #   Disjoint Dev/Sealed split loader & Token-F1 scoring
│   ├── memsys/                      #   Extractor, BM25 index, Wilson Forum gate, Forum-Aware CoSMo
│   ├── results/                     #   deepseek_summary.json + 3 PNG charts (ablation, RSI, M5 Pareto)
│   ├── tests/test_cosmo_forum.py    #   8 deterministic unit, DAG concurrency & boundary tests
│   ├── memory_system.py             #   Unified M0-M5 MemorySystem presets & config
│   ├── rsi_runner.py                #   Matched-budget RSI outer loop + M5 budget sweep
│   ├── plot_results.py              #   Generates m0_m5_ablation.png, rsi_generalization.png, m5_budget_pareto.png
│   ├── write_report.py              #   Generates RESULTS.md from deepseek_summary.json
│   └── RESULTS.md                   #   Track 2 standalone numeric report
└── 26Fall_NLP_Assignment_1_CSC6052_5051_MDS5110_completed.ipynb
```

---

## Quick Reproduction

### 1. Track 1 (`final_project/` — CPU, zero API cost)

```bash
cd final_project
pip install -r requirements.txt
python3 -m unittest tests.test_protocols -v
python3 -m a5.replay
# Optional full 5-seed search re-run (~155s):
# python3 -m a5.run
```

### 2. Track 2 (`cosmo_memory_a5/` — Offline deterministic verification & DeepSeek pipeline)

From repository root (`nlp-project/`):

```bash
pip install -r cosmo_memory_a5/requirements.txt

# Offline zero-cost verification (8 unit tests + mock end-to-end RSI + M5 sweep)
python3 -m unittest discover -s cosmo_memory_a5/tests -p "test_*.py" -v
python3 -m cosmo_memory_a5.rsi_runner --mock --max-qa 20 --sweep-m5

# Full DeepSeek reproduction (uses local SQLite cache in cosmo_memory_a5/llm_cache/ + runtime API key)
# Set DEEPSEEK_API_KEY / CODEGOAI_DEEPSEEK_API_KEY or DEEPSEEK_ENV_FILE before running:
python3 -m cosmo_memory_a5.rsi_runner --backend deepseek --workers 16 --details --sweep-m5 --out cosmo_memory_a5/results/deepseek_summary.json
python3 -m cosmo_memory_a5.plot_results --summary cosmo_memory_a5/results/deepseek_summary.json --out-dir cosmo_memory_a5/results
python3 -m cosmo_memory_a5.write_report --summary cosmo_memory_a5/results/deepseek_summary.json --out cosmo_memory_a5/RESULTS.md
```
