# Poster Session Presentation Pack (Track A, Brief A5)

**Title:** *When Does Keeping a Better Edit Backfire?*  
**Course:** CSC5051 / CSC6052 / MDS5110 Natural Language Processing, Fall 2026 (CUHK-Shenzhen)  
**Interactive Laptop Demo:** Open `deliverables/demo_replay.html` in any browser (100% offline).

---

## Version 1: 90-Second Elevator Pitch (For Passing Visitors & Peers)

**0:00–0:20 | The Hook (Point to top-left KPI box)**  
Imagine a customer writes: *"I was charged, I want a refund."* Our classifier predicts *shipping*—only because the ticket came from the mobile app, where 92% of training tickets happened to be shipping. Under Brief A5 (RSI-Exam), we ask: if an agent gets eight edits on a visible Dev split, does keeping every Dev improvement beat starting fresh each time on sealed test data?

**0:20–0:50 | The Reversal (Point to both KPI boxes)**  
The answer flips across tasks. On synthetic support tickets, iterative search wins on 4 of 5 seeds, lifting held-out macro F1 from **0.524 to 0.673** because it stacks intent cues on top of early shortcuts. Yet on seed 4, it rejects removing the channel tag because Dev drops 14 points—giving up nearly 6 points under distribution shift.

**0:50–1:15 | Dialogue QA & Cap Trade-off (Point to Section 02 & Bar Chart)**  
On LoCoMo long-conversation QA with `deepseek-v4.1-flash`, the winner reverses: independent search wins (**0.4041 vs. 0.3950**). Iterative search accepts a 6-segment compression step early, and no later edit reverses it, while independent ten-hit retrieval passes 8 segments. A separate sweep shows our protected merge bundle helps at $N{=}6$ (+0.0228 Sealed) but hurts at $N{=}12$ (−0.0097).

**1:15–1:30 | Takeaway & Limitation**  
Greedy Dev retention only helps when later edits can repair early mistakes. Our scope is two local benchmarks (one synthetic, two conversations per LoCoMo split), and we can step through both failure traces right here on our laptop demo.

---

## Version 2: 4-Minute Rated Pitch (Primary Presentation)

*(See `deliverables/TALK_4MIN.md` for the verbatim 4-minute script; quick timing anchors below.)*

- **0:00–0:35:** Refund ticket hook + matched 8-edit setup + point to the two opposite arrows.
- **0:35–1:35:** Support tickets (92% shortcut, 4/5 seeds, Seed 4 keep vs. remove tag table: 0.987 vs. 0.846 Dev → 0.799 vs. 0.857 Shift).
- **1:35–2:35:** LoCoMo dialogue QA (M1 starter 0.3752, Independent 0.4041 with 8 segments vs. Iterative 0.3950 capped at 6; QA #241 distraction example).
- **2:35–3:35:** M5 budget sweep chart (N=8 tall purple Dev bar +0.0342 vs. tiny green Sealed bar +0.0008; N=12 reversal −0.0104 / −0.0097; unprotected N=12 vs. protected N=10).
- **3:35–4:00:** Honest limitations (retrospective grid, zero sealed outcome votes, two conversations per split) + return to the refund ticket takeaway.

---

## Version 3: 5-Minute Deep-Dive Walkthrough (With Laptop Replay Demo)

Use the 4-minute script above, plus **60 seconds on the laptop (`demo_replay.html`)** walking TAs/instructors through two concrete failure traces:

1. **Intent Seed 1 & Seed 2 (`demo_replay.html` → Support Tickets tab):**
   - Show Seed 1: Independent picks `channel_feature` (Dev 0.921, Held-out **0.128**, Shift **0.000**), flipping `[app] ... charged ... refund` → `shipping`. Iterative stacks `cue_lexicon` + `strong_fit` to recover to **0.695**.
   - Show Seed 2: Iterative accepts `stopwords` for a **+0.000048** Dev gain (0.950124 → 0.950172), losing **15.1 points** on held-out (0.623 → 0.472).
2. **LoCoMo QA #241 vs. QA #262 (`demo_replay.html` → Dialogue QA tab):**
   - Show QA #241 (*Calvin & Frank Ocean collaboration*): M2 (15 raw segments) is distracted by a May 2023 tour date (F1=0.0); M5 (6 compressed segments) answers `August 2022` (F1=1.0).
   - Show QA #262 (*Dave's favorite band at April 2023 festival*): M1 (5 BM25 hits) answers `Aerosmith` (F1=1.0); M4 (6 CoSMo segments) abstains (`Insufficient evidence`, F1=0.0).

---

## Q&A Defense Bank (10 Likely TA / Peer Questions)

1. **Why did you use fixed mutation catalogs instead of an unconstrained LLM coding agent?**  
   To isolate the *retention rule* (independent vs. iterative) as the sole independent variable under a strictly matched 8-proposal budget. An unconstrained agent confounds proposal quality with retention policy.

2. **Why is the Reference score (0.853) higher than the Seed 4 tag-removed score (0.828)?**  
   They are different configurations. Seed 4's rejected edit only toggles `strip_channel=True` on top of that seed's kept lineage (isolating the tag effect: 0.824 → 0.828 held-out, 0.799 → 0.857 Shift). The non-searched Reference also sets `word_bigrams`, `C=1.0`, `max_features=4000`, and `cue_lexicon`, calibrating task headroom just like RSI-Exam's reference anchor.

3. **How do you guarantee zero data leakage into the sealed evaluation?**  
   On support tickets, each candidate runs in a fresh subprocess (`a5/worker.py`) that never receives held-out or shift file paths; sealed files are opened only after all 5 seeds freeze their submissions. On LoCoMo, Dev (`conv-42, 44`) and Sealed (`conv-47, 50`) are disjoint conversations with separate memory stores, `dev_ledger_forwarded=False`, and `update_forum_outcomes=False`, verified by unit tests (`sealed_forum_outcome_votes == 0` across all 17 conditions).

4. **Is the M5 budget sweep also a single-shot sealed evaluation?**  
   No, and we explicitly flag this in the report and poster. Every row of the M5 sweep was scored on both Dev and Sealed, so ranking by Dev (unprotected $N{=}12$ overall; protected $N{=}10$ in family) is retrospective exploratory analysis. Confirming it requires a fresh holdout split.

5. **Why did M3 tie Independent (`0.4041`) and M4 tie M5 (`0.3833`) on Sealed?**  
   Because no outcome votes are allowed on Sealed (`0` votes), `MemoryForumLedger` falls back to uniform priors there. M3 beats M1 on Sealed (+0.0289, 95% CI [+0.0058, +0.0509]) because it retrieves 10 candidates (passing 8 segments) rather than 5—not because of forum voting.

6. **Why did `iterative_forum` produce the exact same lineage as `iterative_no_forum`?**  
   At Step 1, `enable_forum` scored lower on Dev (0.3656 vs. 0.3700 starter) and was rejected. Even though the shared Dev ledger tracked 678 memories over 1,954 outcome events, the subsequent accepted edits (`enable_cosmo`, `merge_loose_040`, `top_k_10`) were identical.

7. **How much of the intent task's +0.149 gain is just Seed 1?**  
   76% of the summed paired differences come from Seed 1 (where independent search picks `channel_feature` and collapses to 0.128). Even without Seed 1, iterative still wins on 3 of the other 4 seeds (median paired gain +0.072), while Seed 2 shows a concrete noise-driven regression (−0.151).

8. **Why use `deepseek-v4.1-flash` with `reasoning_effort=none`?**  
   It provides a fast, deterministic, low-cost frozen backbone so we can isolate memory-harness changes across 812 QA pairs × 17 experimental conditions without confounding variable-length chain-of-thought reasoning.

9. **What does it cost to reproduce your headline numbers?**  
   Zero API dollars and under 1 minute offline. Running `bash reproduce.sh` runs all unit tests, replays all 5 intent seeds on CPU, and rebuilds all LoCoMo figures and tables from saved `deepseek_summary.json` (which logged 22,582 SQLite cache hits in 26.28s).

10. **What concrete design rule follows from your findings?**  
    Two rules: (1) add a minimum Dev improvement threshold (or validation perturbation) to block noise edits like Seed 2's +0.000048 stop-word trap, and (2) periodically compare promising edits against the *starter* as well as the current incumbent so early architectural commitments (like 6-segment compression) don't permanently cap performance.
