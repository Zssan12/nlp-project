# When does keeping a better edit backfire?

CSC5051 · Fall 2026 · Track A, Brief A5

[Poster (A2)](deliverables/poster.pdf) · [Four-minute talk](deliverables/TALK_4MIN.md) · [Report (3 pages including references; 6-page body limit)](deliverables/report.pdf) · [Evidence and failure cases](COMBINED_REPORT.md)

Give each policy eight edits. Independent search starts over each time. Iteration builds on every Dev improvement. **The winner changes with the task.**

| Held-out result | Starter | Independent | Iterative |
| --- | ---: | ---: | ---: |
| [Support tickets](final_project/results/summary.json), macro F1, five seeds | 0.371 | 0.524 ± 0.222 | **0.673 ± 0.127** |
| [LoCoMo](cosmo_memory_a5/results/deepseek_summary.json), token F1, one edit order | 0.3752 | **0.4041** | 0.3950 |

On seed 4, removing the channel tag hurts Dev but helps under shift. In dialogue, an early compression step survives even when a later retrieval edit works better alone. The [separate budget sweep](cosmo_memory_a5/RESULTS.md) scores every row on both splits. Ranked retrospectively by Dev alone, unprotected N=12 leads overall; N=10 leads only among protected rows.

## Reproduce offline

Run from the repository root in a virtual environment. Original intent run: Python 3.11, scikit-learn 1.8.0, NumPy 2.4.3, CPU. Offline replay also checked with Python 3.13, scikit-learn 1.10.0, NumPy 2.5.5 and Matplotlib 3.11.2. Dialogue model: `deepseek-v4.1-flash`, reasoning effort `none`.

~~~sh
python -m pip install -r final_project/requirements.txt -r cosmo_memory_a5/requirements.txt
(cd final_project && python -m unittest tests.test_protocols && python -m a5.replay)
python -m unittest discover -s cosmo_memory_a5/tests
python -m cosmo_memory_a5.plot_results --summary cosmo_memory_a5/results/deepseek_summary.json --out-dir cosmo_memory_a5/results
python -m cosmo_memory_a5.write_report --summary cosmo_memory_a5/results/deepseek_summary.json --out cosmo_memory_a5/RESULTS.md
~~~

The intent replay scores saved configurations. The last two commands rebuild figures and tables from saved results without calling a model. See [intent search](final_project/README.md) and [dialogue evaluation](cosmo_memory_a5/README.md) for the full runs.

## Prepare the presentation

Print [poster.html](deliverables/poster.html) at 100% with background graphics, CSS page size and no browser headers. Its A2 layout and university masthead come from the [course poster template](https://docs.google.com/presentation/d/1pBJuB-wazGyGHTiDNQ6msihS2cyyZDYL71VgE6o3FrE/edit). In `deliverables/` run `tectonic report.tex` using the included [course style](https://www.overleaf.com/read/nkgjmyqghssh). Fill in names, student IDs, contact email and contribution shares before submission.
