# When does keeping a better edit backfire?

CSC5051 / CSC6052 / MDS5110 · Fall 2026 · Track A, Brief A5

[Poster (A2)](deliverables/poster.pdf) · [Report (6-page body, NeurIPS format)](deliverables/report.pdf) · [Presentation Pack (90s / 4m / 5m + Q&A)](deliverables/PRESENTATION_SCRIPTS.md) · [Four-minute talk](deliverables/TALK_4MIN.md) · [Interactive Offline Replay Demo](deliverables/demo_replay.html) · [Evidence and failure cases](COMBINED_REPORT.md)

Give each policy eight edits. Independent search starts over each time. Iteration builds on every Dev improvement. **The winner changes with the task.**

| Held-out result | Starter | Independent | Iterative |
| --- | ---: | ---: | ---: |
| [Support tickets](final_project/results/summary.json), macro F1, five seeds | 0.371 | 0.524 ± 0.222 | **0.673 ± 0.127** |
| [LoCoMo](cosmo_memory_a5/results/deepseek_summary.json), token F1, one edit order | 0.3752 | **0.4041** | 0.3950 |

On seed 4, removing the channel tag hurts Dev (0.987 → 0.846) but helps under shift (0.799 → 0.857). In dialogue, an early compression step survives even when a later retrieval edit works better alone. The [separate budget sweep](cosmo_memory_a5/RESULTS.md) scores every row on both splits. Ranked retrospectively by Dev alone, unprotected N=12 leads overall; N=10 leads only among protected rows.

## Reproduce offline (one command)

Run from the repository root in a virtual environment. Original intent run: Python 3.11, scikit-learn 1.8.0, NumPy 2.4.3, CPU. Offline replay also checked with Python 3.13, scikit-learn 1.10.0, NumPy 2.5.5 and Matplotlib 3.11.2. Dialogue model: `deepseek-v4.1-flash`, reasoning effort `none`.

~~~sh
python3 -m pip install -r requirements.txt
bash reproduce.sh
~~~

`reproduce.sh` runs all unit tests, replays all five intent seeds from saved configurations, and rebuilds all LoCoMo figures and tables from saved results without calling an API. See [intent search](final_project/README.md) and [dialogue evaluation](cosmo_memory_a5/README.md) for the full runs.

## Team

| Member | Student ID | Email | Share |
| --- | --- | --- | ---: |
| Ziqi Gong (宫梓棋) | 226040234 | `226040234@link.cuhk.edu.cn` | 30% |
| Jinzhe Zhang (张锦哲) | 226040204 | `226040204@link.cuhk.edu.cn` | 30% |
| Xinyang Zhai (翟鑫扬) | 226040195 | `226040195@link.cuhk.edu.cn` | 40% |

## Deliverables & presentation

- **Poster (`deliverables/poster.pdf`):** Submission-ready A2 PDF exported from [poster.html](deliverables/poster.html) using the [course poster template](https://docs.google.com/presentation/d/1pBJuB-wazGyGHTiDNQ6msihS2cyyZDYL71VgE6o3FrE/edit).
- **Final Report (`deliverables/report.pdf`):** Submission-ready 6-page NeurIPS-format PDF compiled from `deliverables/report.tex` using the included [course style](https://www.overleaf.com/read/nkgjmyqghssh).
- **Poster-Day Laptop Demo (`deliverables/demo_replay.html`):** Double-click to open locally in any browser—no internet or server needed.
- **Presentation Scripts (`deliverables/PRESENTATION_SCRIPTS.md` & `deliverables/TALK_4MIN.md`):** 90-second, 4-minute, and 5-minute scripts plus a 10-question Q&A bank.
