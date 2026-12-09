# CoSMo Split-Merge + Memory Forum + Matched-Budget RSI Results (`cosmo_memory_a5`)

## 1. Experimental Setup & Isolation Protocol

- **Model / Backend**: `deepseek-v4.1-flash` (`reasoning_effort=none`)
- **Strict Split**: Dev = `conv-42, conv-44` (418 QA, 1236 extracted memories) | Local Sealed Holdout = `conv-47, conv-50` (394 QA, 1238 extracted memories)
- **Matched Outer-Loop Budget**: `8` mutations from `MUTATION_CATALOG` evaluated on Dev only; Sealed Holdout scored once after freezing every configuration.
- **Forum Outcome Boundary**: Dev online feedback uses `update_forum_outcomes=True`; Sealed enforces zero label leakage (`update_forum_outcomes=False`, `dev_ledger_forwarded=False`, `sealed_forum_outcome_votes=0` across all conditions).
- **Runtime & Token Usage**: wall time `26.28s` (workers=`16`), live API calls=`0`, cache hits=`22582`, total tokens=`0` (prompt=`0`, completion=`0`).

## 2. M0–M5 Controlled Ablation (Dev vs. Sealed Holdout)

| Condition | Dev F1 | Sealed F1 | Gap (Dev − Sealed) | Avg Segments $N$ | Forum Votes (Dev / Sealed) | Paired Δ vs M1 (95% Bootstrap CI) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| `M0_no_memory` | 0.0806 | 0.0324 | +0.0482 | 0.00 | 0 / 0 | -0.3428 [-0.3849, -0.3025] |
| `M1_baseline_bm25` | 0.3700 | 0.3752 | -0.0052 | 5.00 | 0 / 0 | reference (0.0000) |
| `M2_long_chain_raw` | 0.3379 | 0.3659 | -0.0281 | 15.00 | 0 / 0 | -0.0093 [-0.0388, +0.0198] |
| `M3_memory_forum` | 0.3778 | 0.4041 | -0.0263 | 8.00 | 3317 / 0 | +0.0289 [+0.0058, +0.0509] |
| `M4_cosmo_split_merge` | 0.3876 | 0.3833 | +0.0043 | 6.00 | 0 / 0 | +0.0081 [-0.0137, +0.0340] |
| `M5_forum_cosmo` | 0.3614 | 0.3833 | -0.0219 | 6.00 | 2508 / 0 | +0.0081 [-0.0137, +0.0340] |

> **Attribution Note (Zero-Leakage Sealed vs. Dev Online Feedback)**: Because Sealed enforces `update_forum_outcomes=False` (`0` outcome votes), `M3_memory_forum` (`0.4041`) equals `M1_baseline_bm25+top_k_10` (`0.4041`) and `M5_forum_cosmo` (`0.3833`) equals `M4_cosmo_split_merge` (`0.3833`) on Sealed; `M3` vs `M1` on Sealed reflects the zero-leakage `top_k=10, max_items=8` retrieval budget.

![M0-M5 Ablation](results/m0_m5_ablation.png)

### Per-Category Sealed Token-F1 Breakdown

| Condition | Single-hop | Temporal | Multi-hop | Open-domain | Adversarial |
| --- | ---: | ---: | ---: | ---: | ---: |
| `M0_no_memory` | 0.0270 | 0.0055 | 0.0663 | 0.0451 | 0.0232 |
| `M1_baseline_bm25` | 0.1925 | 0.4795 | 0.0814 | 0.5236 | 0.1805 |
| `M2_long_chain_raw` | 0.2242 | 0.4601 | 0.2906 | 0.4855 | 0.1604 |
| `M3_memory_forum` | 0.2024 | 0.5153 | 0.2673 | 0.5305 | 0.2228 |
| `M4_cosmo_split_merge` | 0.1850 | 0.4909 | 0.2446 | 0.5269 | 0.1689 |
| `M5_forum_cosmo` | 0.1850 | 0.4909 | 0.2446 | 0.5269 | 0.1689 |

## 3. Matched-Budget RSI Outer-Loop Comparison

| Policy | Final Selected Condition | Dev F1 | Sealed F1 | Gap (Dev − Sealed) |
| --- | --- | ---: | ---: | ---: |
| `independent` | `M1_baseline_bm25+top_k_10` | 0.3925 | 0.4041 | -0.0116 |
| `iterative_no_forum` | `M1_baseline_bm25+enable_cosmo+merge_loose_040+top_k_10` | 0.3866 | 0.3950 | -0.0084 |
| `iterative_forum` | `M1_baseline_bm25+enable_cosmo+merge_loose_040+top_k_10` | 0.3866 | 0.3950 | -0.0084 |

- **Iterative-Forum Ledger Stats (Dev outer-loop only, `sealed_forum_outcome_votes=0`)**: `self_citations=1954`, `outcome_events=1954`, `tracked_memories=678`, `collapsed_memories=10`.

![RSI Generalization](results/rsi_generalization.png)

### Outer-Loop Proposal History

| Step | Mutation | Independent Dev F1 | Iterative (No Forum) Dev F1 (Kept) | Iterative (Forum ON) Dev F1 (Kept) |
| ---: | --- | ---: | ---: | ---: |
| 1 | `enable_forum` | 0.3700 | 0.3700 (N) | 0.3656 (N) |
| 2 | `enable_cosmo` | 0.3734 | 0.3734 (Y) | 0.3734 (Y) |
| 3 | `long_chain_expand` | 0.3379 | 0.3201 (N) | 0.3201 (N) |
| 4 | `tight_segments_4` | 0.3569 | 0.3684 (N) | 0.3684 (N) |
| 5 | `merge_loose_040` | 0.3700 | 0.3773 (Y) | 0.3773 (Y) |
| 6 | `merge_strict_070` | 0.3700 | 0.3734 (N) | 0.3734 (N) |
| 7 | `top_k_10` | 0.3925 | 0.3866 (Y) | 0.3866 (Y) |
| 8 | `disable_forum` | 0.3700 | 0.3866 (N) | 0.3866 (N) |

## 4. M5 Relaxed Segment Budget & Forum-Aware Protection Sweep

| Variant | Budget $N$ | Dev F1 | Sealed F1 | Gap (Dev − Sealed) | Avg Seg (Sealed) | Forum Votes (D / S) | Multi-hop | Temporal | Adversarial |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `M5_baseline_N6` | 6 | 0.3399 | 0.3833 | -0.0434 | 6.00 | 2508 / 0 | 0.2446 | 0.4909 | 0.1689 |
| `M5_forum_opt_N6` | 6 | 0.3721 | 0.4061 | -0.0340 | 6.00 | 2281 / 0 | 0.2433 | 0.5204 | 0.1959 |
| `M5_baseline_N8` | 8 | 0.3704 | 0.4136 | -0.0432 | 7.99 | 3344 / 0 | 0.2571 | 0.5277 | 0.2087 |
| `M5_forum_opt_N8` | 8 | 0.4046 | 0.4144 | -0.0098 | 7.98 | 3091 / 0 | 0.2571 | 0.5333 | 0.2067 |
| `M5_baseline_N10` | 10 | 0.4002 | 0.4271 | -0.0268 | 9.98 | 4134 / 0 | 0.2059 | 0.5559 | 0.2407 |
| `M5_forum_opt_N10` | 10 | 0.4116 | 0.4338 | -0.0222 | 9.85 | 3758 / 0 | 0.2493 | 0.5651 | 0.2061 |
| `M5_baseline_N12` | 12 | 0.4211 | 0.4364 | -0.0153 | 11.86 | 4681 / 0 | 0.2337 | 0.5600 | 0.2211 |
| `M5_forum_opt_N12` | 12 | 0.4107 | 0.4267 | -0.0160 | 11.23 | 4163 / 0 | 0.2337 | 0.5625 | 0.1892 |

> **Sweep Attribution**: Forum outcome-vote protection acts during the **Dev** online-feedback loop (lifting `M5_baseline_N8 -> M5_forum_opt_N8` from `0.3704` to `0.4046`, `+0.0342`, shrinking the Dev–Sealed gap from `-0.0432` to `-0.0098`). On **Sealed** (`0` outcome votes), gains (`0.3833 -> 0.4061` at $N=6$, `0.4136 -> 0.4144` at $N=8$, `0.4271 -> 0.4338` at $N=10$) arise purely from zero-leakage structural changes (`top_k=12`, `merge=0.40`, BM25 Top-2 anchor protection).

![M5 Budget Pareto](results/m5_budget_pareto.png)


## 5. Qualitative Failure & Contrast Traces (Sealed Split)

### `long_chain_distraction_repaired_by_cosmo` (QA #241, category `2`)
- **Question**: When did Calvin and Frank Ocean start collaborating?
- **Gold Answer**: `August 2022`
- **`M2_long_chain_raw`**: pred=`By late May 2023 (touring together 'last week' as of 2023-05-31; tour already referenced on 2023-04-20).` | F1=`0.0` | segments=`15`
- **`M5_forum_cosmo`**: pred=`August 2022` | F1=`1.0` | segments=`6`

### `cosmo_segment_budget_info_loss` (QA #262, category `4`)
- **Question**: Which band was Dave's favorite at the music festival in April 2023?
- **Gold Answer**: `Aerosmith`
- **`M1_baseline_bm25`**: pred=`Aerosmith` | F1=`1.0` | segments=`5`
- **`M4_cosmo_split_merge`**: pred=`Insufficient evidence` | F1=`0.0` | segments=`6`

### `m5_sealed_residual_error` (QA #0, category `3`)
- **Question**: What are John's suspected health problems?
- **Gold Answer**: `Obesity`
- **`M5_forum_cosmo`**: pred=`Not mentioned in evidence` | F1=`0.0` | segments=`6`

## 6. Reproduction Commands

```bash
# Offline deterministic verification (zero API cost)
python3 -m unittest discover -s cosmo_memory_a5/tests -p "test_*.py" -v
python3 -m cosmo_memory_a5.rsi_runner --mock --max-qa 20 --sweep-m5

# Live DeepSeek reproduction (reads DEEPSEEK_API_KEY / CODEGOAI_DEEPSEEK_API_KEY from env or local .env)
python3 -m cosmo_memory_a5.rsi_runner --backend deepseek --workers 24 --details --sweep-m5 --out cosmo_memory_a5/results/deepseek_summary.json
python3 -m cosmo_memory_a5.plot_results --summary cosmo_memory_a5/results/deepseek_summary.json --out-dir cosmo_memory_a5/results
python3 -m cosmo_memory_a5.write_report --summary cosmo_memory_a5/results/deepseek_summary.json --out cosmo_memory_a5/RESULTS.md
```
