# Reproduction index

Use the installation steps in [README.md](README.md). Run commands from this
artifact's root. Figures and tables are identified by content rather than
number, so this index does not depend on the manuscript's numbering.

## Figures

The bundled PDFs are in [figures/reference/](figures/reference/). Run
`python -B reproduce.py --quick` for the Python plots and weighted stability
bottleneck distances, with stored erosion values. The other five reference plots are redrawn in `build/figures/`.

For the clean weighted Q-rank diagram (all seven inputs), run
`python -B figures/render_clean_weighted_rank.py` with pdfLaTeX, TikZ, and
the standalone class. This writes `build/figure6/clean_weighted_rank.pdf`
and its TeX from the archived intervals, without recomputing invariants.
The output directory name `figure6` is historical and does not identify the
figure number in every manuscript version.
Use `--tex-only` to generate TeX without compiling it. The Python renderer
also produces separate clean detail panels in a different layout.

| Figure or supplementary plot | PDF basename |
| --- | --- |
| Clean filtrations of the seven inputs | `clean_filtration.pdf` |
| Supplementary clean Q-size curves for the Klein bottle and two projective-plane examples | `clean_sizes.pdf` |
| Clean weighted Q-rank diagrams | `clean_weighted_rank.pdf` |
| Clean and noisy filtrations at matched scales | `noisy_filtration.pdf` |
| Noisy Q-rank curves and weighted diagrams | `noisy_qrank.pdf` |
| Signed corank diagrams | `signed_corank.pdf` |

## Tables and checks

| Manuscript result | Where to look |
| --- | --- |
| Clean inputs and reference-stage Q-sizes | The seven clean input IDs and two presentation methods are listed in [native/tasks.json](native/tasks.json). The stored Q-size records are in [native/reference/workers/](native/reference/workers/). The three additional clean reference-stage coranks are analytical, not worker runs. |
| Weighted stability checks | [stability/reference/weighted-stability.csv](stability/reference/weighted-stability.csv) contains all 48 comparisons at seed 101. Filter `eta` to `0.01` for the displayed table. `--quick` regenerates `build/weighted-stability/weighted-stability.csv` and its matching certificates. The erosion distances are stored reference inputs; this step does not rerun the upstream invariants. |
| Historical computation times | In the 54 records indexed by [native/tasks.json](native/tasks.json), use `runtime.wall_seconds`. The paper's Edge-path and Morse-reduced columns correspond to `spanning-tree` and `morse`, respectively. Unrun corank entries are not timings. New local runtimes need not match the historical measurements. |

To independently recompute the erosion column from the same stored rank
tables, run `python -B stability/compute_erosion.py`. This prints the 48
distances and certificates as JSON without running `--native`.

`python -B reproduce.py --check` verifies the archive's file hashes and
checks the stored weighted and native certificates. Its native verification
summary is `build/certificate-replay/reproduction-summary.json`.
`python -B reproduce.py --native` is the separate full recomputation of the
54 recorded invariant tasks from the frozen distance matrices; its summary
is `build/native-recomputed/reproduction-summary.json`. Neither command
requires access to the original computing cluster.
