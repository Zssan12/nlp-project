# CoSMo + Memory Forum + RSI Sealed Evaluation (`cosmo_memory_a5`)

This directory extends the repository's CSC5051 Fall 2026 Track A (Brief A5) effort alongside [`final_project/`](../final_project/README.md) without overwriting any teammate files.

## How the Two Tracks Align

| Track | Path | Task | Core Mechanism | Status |
|---|---|---|---|---|
| **Track 1 (Teammate `Hamood911op`)** | `final_project/` | Synthetic 6-way support-intent classification with `[channel]` shortcut | Matched-budget `independent` vs `iterative` revision in clean subprocesses | Complete, zero-cost, replay verified |
| **Track 2 (`cosmo_memory_a5/`)** | `cosmo_memory_a5/` | `locomo_longterm_memory` multi-session QA (Dev `conv-42,44` vs Local Sealed `conv-47,50`) | **M0–M5** controlled matrix: Memory-Off (`M0`), BM25 (`M1`), Long-Chain Raw (`M2`), Memory Forum Wilson Gating (`M3`), CoSMo Split-Merge (`M4`), and `M3+M4` (`M5`) + RSI outer loop | Integrated & offline-verified (`--mock`); awaiting API budget approval for live LLM runs |

## Architecture Modules

- `eval/dataset.py`: Strict `DEV_INDICES = [0, 1]` vs `SEALED_INDICES = [2, 3]` split over `data/conversations_visible.json` (812 QA across 5 complexity categories).
- `eval/scoring.py`: Token-level F1, 5-category breakdown, and overfitting gap $\Delta_{\text{gen}} = \text{F1}_{\text{Dev}} - \text{F1}_{\text{Sealed}}$.
- `memsys/forum_gate.py`: Outcome-gated **Memory Forum** ranking & folding (`SELF_UPS=1`, `MIN_SCORE=-4`, `WILSON_Z=1.281551565545`), separating `by="self"` citations from `by="outcome"` (+1/-1) signals.
- `memsys/cosmo_chain.py`: **CoSMo Split-Merge** structural optimizer (Gui, Wang et al., ICML 2026) decoupling segment budget $N$ from intra-segment depth via redundancy merging and multi-hop bridge splitting.
- `memory_system.py`: Unified `MemorySystem` preserving `build_memory_system(llm_call)` contract across **M0–M5**.
- `rsi_runner.py`: Matched-budget RSI outer loop (`independent` vs `iterative_no_forum` vs `iterative_forum`) with strict freeze before sealed evaluation.

## Offline Zero-Cost Verification

From repo root (`nlp-project/`):

```bash
python3 -m unittest discover -s cosmo_memory_a5/tests -p "test_*.py" -v
python3 -m cosmo_memory_a5.rsi_runner --mock --max-qa 20
```
