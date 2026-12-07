# Experimental figures

Redraw the experimental figures from the bundled experimental data. This package contains
plotting routines, exact input tables and six reference PDFs. It does not run
fundamental-group or invariant computations.

Use Python 3.13 and the pinned plotting dependencies:

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python3 -B verify_integrity.py
python3 -B regenerate.py --output build
```

Choose `--only clean`, `--only noise`, or `--only corank` to redraw one group.
The five manuscript PDFs produced by the Python renderer are `clean_filtration.pdf`, `clean_sizes.pdf`,
`noisy_filtration.pdf`, `noisy_qrank.pdf`, and
`signed_corank.pdf`, directly in the output directory. PNG previews and other
selected panels are under its `figures/` subdirectory. `plot-manifest.json`
records input hashes, coverage checks and output hashes.

For the seven-space clean weighted Q-rank figure, run the following from
the artifact root (pdfLaTeX with TikZ and standalone is required):

    python -B figures/render_clean_weighted_rank.py

The Python renderer retains the two-projective-plane view as
`clean_weighted_rank_detail.pdf`, separate from the manuscript figure.

The horizontal index `i` denotes a filtration value index; physical thresholds
are retained in the data. Clean/noisy indices differ. Positions in filtration
pictures are schematic layouts; the stored distance matrices define simplices.
Weighted interval diagrams retain the full interval supports and exact weights;
corank intervals may have signed coefficients. Grey tails indicate certified
trivial fundamental groups. No new invariant value is calculated when redrawing.

The data and reference files are read-only inputs. `regenerate.py` checks their
integrity before drawing and confirms the input/source trees remain unchanged.
The scripts expose only the portable rendering interface; native computations
belong to the separate computation supplement.

NumPy and Matplotlib are dependencies, not vendored software. Their names and
third-party attribution remain intact. AI tools assisted implementation and
computational checking; the submission's AI disclosure is separate from these
reproduction instructions.
