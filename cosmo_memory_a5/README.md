# CoSMo + Memory Forum + RSI Sealed Evaluation (`cosmo_memory_a5`)

This directory extends the repository's CSC5051 Fall 2026 Track A (Brief A5) effort alongside [`final_project/`](../final_project/README.md) without overwriting any teammate files.

## How the Two Tracks Align

| Track | Path | Task | Core Mechanism | Status |
|---|---|---|---|---|
| **Track 1 (Teammate `Hamood911op`)** | `final_project/` | Synthetic 6-way support-intent classification with `[channel]` shortcut | Matched-budget `independent` vs `iterative` revision in clean subprocesses | Complete, zero-cost, replay verified |
| **Track 2 (`cosmo_memory_a5/`)** | `cosmo_memory_a5/` | `locomo_longterm_memory` multi-session QA (Dev `conv-42,44` 418 QA vs Local Sealed `conv-47,50` 394 QA) | **M0–M5** controlled matrix (`M0` NoMem, `M1` BM25, `M2` LongRaw, `M3` Memory Forum, `M4` CoSMo Split-Merge, `M5` Forum+CoSMo) + matched-budget RSI outer loop | Complete: DeepSeek (`deepseek-v4.1-flash`) full Dev/Sealed results, plots, and report verified |

## Headline Findings (`deepseek-v4.1-flash`, Full 418 Dev / 394 Sealed QA)

- **Memory Forum Outcome Gating (`M3`, $k=10, N=8$) achieves the strongest Sealed F1 (`0.4041`)**, outperforming the `M1` BM25 baseline (`0.3752`) by **`+0.0289`** (paired 95% bootstrap CI `[+0.0058, +0.0509]`) with major gains on Multi-hop (`0.0814 -> 0.2673`), Temporal (`0.4795 -> 0.5153`), and Adversarial (`0.1805 -> 0.2228`).
- **Unconstrained Long Chains (`M2`, $N=15$) degrade both splits** (`Dev 0.3379`, `Sealed 0.3659` vs `M1` `0.3700 / 0.3752`), confirming context distraction on Temporal, Open-domain, and Adversarial QA.
- **CoSMo Split-Merge (`M4/M5`, $N=6$) compresses chains by 60% vs `M2`** (`15.0 -> 6.0` segments) while improving Sealed F1 over both `M2` (`0.3833` vs `0.3659`) and `M1` (`0.3752`), peaking on Dev (`M4 = 0.3876`).
- **Matched-Budget RSI (`budget=8`)**: `independent` selects `M1+top_k_10` (`Sealed 0.4041`), while both `iterative_no_forum` and `iterative_forum` reject `long_chain_expand` and `tight_segments_4` and converge to `enable_cosmo+merge_loose_040+top_k_10` (`Sealed 0.3950`).

See [`RESULTS.md`](RESULTS.md) for the complete tables, per-category breakdown, failure traces, and charts (`results/m0_m5_ablation.png`, `results/rsi_generalization.png`).

## Architecture Modules

- `eval/dataset.py`: Strict `DEV_INDICES = [0, 1]` vs `SEALED_INDICES = [2, 3]` split over `data/conversations_visible.json` (812 QA across 5 complexity categories).
- `eval/scoring.py`: Token-level F1, 5-category breakdown, and overfitting gap $\Delta_{\text{gen}} = \text{F1}_{\text{Dev}} - \text{F1}_{\text{Sealed}}$.
- `memsys/forum_gate.py`: Outcome-gated **Memory Forum** ranking & folding (`SELF_UPS=1`, `MIN_SCORE=-4`, `WILSON_Z=1.281551565545`), separating `by="self"` citations from `by="outcome"` (+1/-1) signals.
- `memsys/cosmo_chain.py`: **CoSMo Split-Merge** structural optimizer (Gui, Wang et al., ICML 2026) decoupling segment budget $N$ from intra-segment depth via redundancy merging and multi-hop bridge splitting.
- `memory_system.py`: Unified `MemorySystem` preserving `build_memory_system(llm_call)` contract across **M0–M5**.
- `llm_client.py`: Thread-safe OpenAI-compatible DeepSeek client with SQLite prompt cache (`llm_cache/`) and runtime secret loading from `DEEPSEEK_API_KEY` / `CODEGOAI_DEEPSEEK_API_KEY` / `DEEPSEEK_ENV_FILE`.
- `rsi_runner.py`: Matched-budget RSI outer loop (`independent` vs `iterative_no_forum` vs `iterative_forum`) with exact dependency-DAG concurrency and strict freeze before sealed evaluation.
- `plot_results.py` & `write_report.py`: Generates `results/m0_m5_ablation.png`, `results/rsi_generalization.png`, and `RESULTS.md` directly from `results/deepseek_summary.json`.

## Reproduce

From repo root (`nlp-project/`):

```bash
pip install -r cosmo_memory_a5/requirements.txt

# 1. Offline deterministic verification (zero API cost)
python3 -m unittest discover -s cosmo_memory_a5/tests -p "test_*.py" -v
python3 -m cosmo_memory_a5.rsi_runner --mock --max-qa 20

# 2. Live DeepSeek comparison (set DEEPSEEK_API_KEY or DEEPSEEK_ENV_FILE)
python3 -m cosmo_memory_a5.rsi_runner --backend deepseek --workers 24 --details --out cosmo_memory_a5/results/deepseek_summary.json
python3 -m cosmo_memory_a5.plot_results --summary cosmo_memory_a5/results/deepseek_summary.json --out-dir cosmo_memory_a5/results
python3 -m cosmo_memory_a5.write_report --summary cosmo_memory_a5/results/deepseek_summary.json --out cosmo_memory_a5/RESULTS.md
```
