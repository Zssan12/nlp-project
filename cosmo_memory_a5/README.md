# Long-conversation QA: what survives compression?

[Main comparison](../COMBINED_REPORT.md) · [Results and proposal histories](RESULTS.md) · [Saved run](results/deepseek_summary.json)

The matched search starts at BM25 and gets eight edits. Independent search increases retrieval to ten (Dev 0.3925, Sealed 0.4041). Both iterative runs also retrieve ten but keep a six-segment compression step (0.3866, 0.3950). Neither retains the forum edit.

The M0–M5 matrix compares memory systems. The separate M5 grid holds retrieval at twelve and varies the segment cap. The protected bundle reserves two BM25 hits, changes merge priority and lowers the overlap threshold from 0.55 to 0.40. It gains 0.0342 Dev but just 0.0008 Sealed at eight; both differences reverse at twelve. Every grid row was scored on both splits. Sorting by Dev puts unprotected N=12 first overall and N=10 first among protected rows.

Dev (indices 0, 1) permits outcome feedback. Sealed (2, 3) uses separate memories, no forwarded ledger and no outcome updates. Zero votes document the feedback boundary, not how often the split was scored.

## Architecture Modules

- `eval/dataset.py`: Strict `DEV_INDICES = [0, 1]` vs `SEALED_INDICES = [2, 3]` split over `data/conversations_visible.json` (812 QA across 5 complexity categories).
- `eval/scoring.py`: Token-level F1, 5-category breakdown, and overfitting gap $\Delta_{\text{gen}} = \text{F1}_{\text{Dev}} - \text{F1}_{\text{Sealed}}$.
- `memsys/forum_gate.py`: Outcome-gated **Memory Forum** ranking & folding (`SELF_UPS=1`, `MIN_SCORE=-4`, `WILSON_Z=1.281551565545`) with optional `protect_top_k` anchor protection.
- `memsys/cosmo_chain.py`: **CoSMo Split-Merge** structural optimizer with `forum_aware` primary selection and `protect_top_relevance` budget preservation.
- `memory_system.py`: Unified `MemorySystem` preserving `build_memory_system(llm_call)` contract across **M0–M5** and optimized variants.
- `llm_client.py`: Thread-safe OpenAI-compatible DeepSeek client with SQLite prompt cache (`llm_cache/`) and runtime secret loading from `DEEPSEEK_API_KEY` / `CODEGOAI_DEEPSEEK_API_KEY` / `DEEPSEEK_ENV_FILE`.
- `rsi_runner.py`: Matched-budget RSI outer loop (`independent` vs `iterative_no_forum` vs `iterative_forum`) and `M5` budget sweep (`--sweep-m5`) with exact dependency-DAG concurrency.
- `plot_results.py` & `write_report.py`: Generates `results/m0_m5_ablation.png`, `results/rsi_generalization.png`, `results/m5_budget_pareto.png`, and `RESULTS.md` directly from `results/deepseek_summary.json`.

## Reproduce

From repo root (`nlp-project/`):

```bash
pip install -r cosmo_memory_a5/requirements.txt

# 1. Offline deterministic verification (zero API cost)
python3 -m unittest discover -s cosmo_memory_a5/tests -p "test_*.py" -v
python3 -m cosmo_memory_a5.rsi_runner --mock --max-qa 20 --sweep-m5

# 2. Optional live run; cache misses incur charges. Set DEEPSEEK_API_KEY or DEEPSEEK_ENV_FILE.
python3 -m cosmo_memory_a5.rsi_runner --backend deepseek --workers 16 --details --sweep-m5 --out cosmo_memory_a5/results/deepseek_summary.json
python3 -m cosmo_memory_a5.plot_results --summary cosmo_memory_a5/results/deepseek_summary.json --out-dir cosmo_memory_a5/results
python3 -m cosmo_memory_a5.write_report --summary cosmo_memory_a5/results/deepseek_summary.json --out cosmo_memory_a5/RESULTS.md
```
