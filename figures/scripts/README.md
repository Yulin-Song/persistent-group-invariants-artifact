# Plotting routines

`regenerate.py` is the public entrypoint. It binds these routines to bundled data
and a separate output directory.

- `selected_figures.py`: selected clean curves, weighted intervals and filtrations.
- `filtration_figures.py`: thresholded edges and triangles at matched physical scales.
- `qrank_figures.py`: Q-rank curves and weighted intervals.
- `qrank_normalized.py`: exact logarithmic normalization and Möbius helper functions.
- `corank_figures.py`: corank stage curves and signed intervals.

Drawing coordinates and labels are presentation; distance matrices, rank values,
interval endpoints and weights are stored experimental inputs. No native worker
or external archive is consulted. PDF creation metadata is omitted.
