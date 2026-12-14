# CoSMo + Memory Forum + RSI Sealed Evaluation (`cosmo_memory_a5`)

This directory implements **Track 2** of our unified CSC5051 Fall 2026 Track A (Brief A5) project alongside [`final_project/`](../final_project/README.md) without overwriting any teammate files. See [`../COMBINED_REPORT.md`](../COMBINED_REPORT.md) for the full dual-track synthesis.

## How the Two Tracks Align

| Track | Path | Task | Core Mechanism | Status |
|---|---|---|---|---|
| **Track 1 (Teammate `Hamood911op`)** | `final_project/` | Synthetic 6-way support-intent classification with `[channel]` shortcut | Matched-budget `independent` vs `iterative` revision in clean subprocesses | Complete, zero-cost, replay verified |
| **Track 2 (`cosmo_memory_a5/`)** | `cosmo_memory_a5/` | `locomo_longterm_memory` multi-session QA (Dev `conv-42,44` 418 QA vs Local Sealed `conv-47,50` 394 QA) | **M0–M5** controlled matrix + **Forum-Aware CoSMo Budget Sweep ($N=6,8,10,12$)** + matched-budget RSI outer loop | Complete: DeepSeek (`deepseek-v4.1-flash`) results, 3 charts, and reports verified |

## Headline Findings (`deepseek-v4.1-flash`, Full 418 Dev / 394 Sealed QA)

- **Zero-Leakage Protocol Boundary**: Online `MemoryForumLedger` outcome updates (`+1` / `-1`) run **only on `Dev`** (`update_forum_outcomes=True`). **`Sealed` enforces `update_forum_outcomes=False` and `dev_ledger_forwarded=False`** (`sealed_forum_outcome_votes=0` across every condition), so `M3_memory_forum` (`0.4041` Sealed) matches `M1_baseline_bm25+top_k_10` (`0.4041`, `+0.0289` vs `M1`, 95% bootstrap CI `[+0.0058, +0.0509]`) via the `top_k=10, max_items=8` retrieval budget.
- **Unconstrained Long Chains (`M2`, $N=15$) degrade both splits** (`Dev 0.3379`, `Sealed 0.3659` vs `M1` `0.3700 / 0.3752`), confirming context distraction.
- **Dev Outcome-Vote Protection + Zero-Leakage Structural Gains (`M5_forum_opt`)**:
  - Original `M5_forum_cosmo` ($N=6$) suffered Dev degradation (`0.3614 < M4 0.3876`) because single `-1` outcome votes during Dev feedback (`2,508` votes) demoted top BM25 anchors out of the tight 6-segment cap.
  - Enabling `forum_aware_cosmo` + `protect_top_relevance=2` + `forum_protect_top_k=2` + `merge_jaccard=0.40` (`M5_forum_opt`) eliminates Dev degradation (`N=6`: `0.3399 -> 0.3721`; `N=8`: `0.3704 -> 0.4046`, `+0.0342`, smallest gap `Δ = -0.0098`) while its zero-leakage structural settings (`top_k=12`, `merge=0.40`, Top-2 BM25 protection) raise Sealed (`0` votes) across compact/mid budgets:
    - **$N=6$**: Sealed `0.3833 -> 0.4061` (surpasses `M3 N=8` at 25% fewer segments).
    - **$N=8$**: Sealed `0.4136 -> 0.4144` with smallest generalization gap (`Δ = -0.0098`).
    - **$N=10$ (Dev-max inside the protected family)**: Dev `0.4116`, Sealed **`0.4338`** (`avg_seg=9.85`, `+0.0586` over `M1`, `+0.0505` over original `M5`, `0` Sealed outcome votes). This is not the Dev-max of the full sweep.
    - **$N=12$ (protection reverses)**: unprotected Dev/Sealed `0.4211 / 0.4364` versus protected `0.4107 / 0.4267`. The full-sweep Dev maximum is the unprotected row. Its Sealed score is reported after the freeze and was not used to choose $N$.
- **Matched-Budget RSI (`budget=8`)**: `independent` selects `M1+top_k_10` (`Sealed 0.4041`), while both `iterative_no_forum` and `iterative_forum` reject `long_chain_expand` and `tight_segments_4` and converge to `enable_cosmo+merge_loose_040+top_k_10` (`Sealed 0.3950`).

See [`RESULTS.md`](RESULTS.md) for the complete numeric tables, per-category breakdown, failure traces, and charts (`results/m0_m5_ablation.png`, `results/rsi_generalization.png`, `results/m5_budget_pareto.png`).

## Architecture Modules

- `eval/dataset.py`: Strict `DEV_INDICES = [0, 1]` vs `SEALED_INDICES = [2, 3]` split over `data/conversations_visible.json` (812 QA across 5 complexity categories).
- `eval/scoring.py`: Token-level F1, 5-category breakdown, and overfitting gap $\Delta_{\text{gen}} = \text{F1}_{\text{Dev}} - \text{F1}_{\text{Sealed}}$.
- `memsys/forum_gate.py`: Outcome-gated **Memory Forum** ranking & folding (`SELF_UPS=1`, `MIN_SCORE=-4`, `WILSON_Z=1.281551565545`) with optional `protect_top_k` anchor protection.
- `memsys/cosmo_chain.py`: **CoSMo Split-Merge** structural optimizer (Gui, Wang et al., ICML 2026) with `forum_aware` primary selection and `protect_top_relevance` budget preservation.
- `memory_system.py`: Unified `MemorySystem` preserving `build_memory_system(llm_call)` contract across **M0–M5** and optimized variants.
- `llm_client.py`: Thread-safe OpenAI-compatible DeepSeek client with SQLite prompt cache (`llm_cache/`) and runtime secret loading from `DEEPSEEK_API_KEY` / `CODEGOAI_DEEPSEEK_API_KEY` / `DEEPSEEK_ENV_FILE`.
- `rsi_runner.py`: Matched-budget RSI outer loop (`independent` vs `iterative_no_forum` vs `iterative_forum`) and `M5` budget Pareto sweep (`--sweep-m5`) with exact dependency-DAG concurrency.
- `plot_results.py` & `write_report.py`: Generates `results/m0_m5_ablation.png`, `results/rsi_generalization.png`, `results/m5_budget_pareto.png`, and `RESULTS.md` directly from `results/deepseek_summary.json`.

## Reproduce

From repo root (`nlp-project/`):

```bash
pip install -r cosmo_memory_a5/requirements.txt

# 1. Offline deterministic verification (zero API cost)
python3 -m unittest discover -s cosmo_memory_a5/tests -p "test_*.py" -v
python3 -m cosmo_memory_a5.rsi_runner --mock --max-qa 20 --sweep-m5

# 2. Live DeepSeek comparison (set DEEPSEEK_API_KEY or DEEPSEEK_ENV_FILE)
python3 -m cosmo_memory_a5.rsi_runner --backend deepseek --workers 16 --details --sweep-m5 --out cosmo_memory_a5/results/deepseek_summary.json
python3 -m cosmo_memory_a5.plot_results --summary cosmo_memory_a5/results/deepseek_summary.json --out-dir cosmo_memory_a5/results
python3 -m cosmo_memory_a5.write_report --summary cosmo_memory_a5/results/deepseek_summary.json --out cosmo_memory_a5/RESULTS.md
```
