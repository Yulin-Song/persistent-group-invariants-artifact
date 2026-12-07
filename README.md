# Persistent group invariant experiments

This research artifact contains the code and data used for the experimental
comparisons of persistent Q-rank and corank in *Notions of Rank for Persistent
Homotopy*, by Neha Kanaginhal, Yulin Song, Isaac Ren, Kamillo Ferry, and
Anthea Monod. It is a standalone source export:
no Git history, account information, scheduler logs, or external source
repository is needed to run it.

See the [reproduction index](REPRODUCIBILITY.md) for the mapping from
manuscript figures and tables to commands and outputs.

## Install

Python 3.13 was used for the reproducibility checks.

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

## Reproduce

Run these commands from this directory. All generated files go into `build/`
or the directory supplied with `--output`.

```sh
# Check the artifact and replay the stored mathematical certificates.
python -B reproduce.py --check

# Redraw the Python plots and recompute weighted bottleneck distances.
python -B reproduce.py --quick

# Recompute all 54 native invariant tasks and validate their outputs.
python -B reproduce.py --native

# Run both the quick and native computations.
python -B reproduce.py --all
```

To redraw the clean seven-space barcode in its manuscript layout, run
`python -B figures/render_clean_weighted_rank.py` (requires LaTeX with TikZ
and the standalone class). The PDF is also bundled.

To recompute only the erosion distances from the stored rank tables, run
`python -B stability/compute_erosion.py`. This separate command prints JSON
for the 48 comparisons and does not run the invariant workers. The quick
workflow uses stored erosion values rather than recomputing them. This command is not
called by `--quick`, `--check` or `--all`.

Running without an option prints help. Full native reproduction uses separate
local worker processes and can take several minutes. Per-worker resource guards
and mathematical validation are retained. No HPC account or remote service is
required.

## Contents and scope

- `native/`: complete workers and separate validators, 15 exact finite metric
  inputs, and 54 recorded native outputs.
- `figures/`: six reference figures, their input data, and drawing code.
- `stability/`: 72 weighted barcodes, 48 clean/noisy comparisons, the scalar
  weighted bottleneck solver, and an independent certificate checker.
- `artifact-manifest.json`: SHA-256 integrity hashes for this export.
- `AI_USAGE.md`: the software assistance disclosure.

The seven clean inputs are a circle, a sphere, a torus,
`W=(S^1 vee S^1) vee S^2`, a Klein bottle, `RP^2 vee S^1`, and `RP^2 times S^1`.
The noisy experiments use the first four spaces, two amplitudes
`eta=0.01,0.03`, and seed `101`. The exact distance matrices are included;
reproduction uses these frozen metrics rather than generating fresh samples.
Mesh shortest-path, flat quotient, and wedge metrics are part of the experiment
definition; display positions are not a substitute for those distances.

Native Q-size reproduction covers seven clean inputs with 17 target groups and
eight noisy inputs with six target groups, each in both presentation methods
(30 tasks). Native corank reproduction covers four clean and eight noisy inputs
in both methods (24 tasks). The three further clean corank examples are analytic
examples in the paper and are not presented as native corank worker runs.
The paper displays twelve of the seventeen clean target groups.
The corank workers support stages and interval targets certified as free or
abelian; unsupported presentations are not assigned a corank by these workers.
Some bundled figure-source tables retain auxiliary cases outside the seven
clean manuscript inputs; the manuscript renderers select their documented cases.

The weighted diagrams are the Möbius inversion of
`r_Q(i,j)=log_|Q|(s_Q(i,j))`. Weighted bottleneck matching splits scalar real mass;
it does not match the prime components separately. In these 48 comparisons,
`d_E=d_B^wt<=delta`. The equality is an observation on these inputs, not a general
identity. Corank interval coefficients can be negative; the coranks themselves
are nonnegative.

Historical native runtimes are retained as measurements. They were recorded on
AMD EPYC 7742 processors with one CPU and 4 GB per job, Linux x86_64,
CPython 3.12.3 and SymPy 1.14.0; numerical-library threads were limited to one
and no GPU was used. New runtimes depend on the local hardware and need not match. Scientific comparison checks
presentations, induced maps, exact image orders, certificates, ranks, and complete
interval-stream digests.

## Citing and reusing this artifact

When citing these experiments, cite the accompanying preprint and the
specific version of this artifact that you used. See [CITATION.cff](CITATION.cff)
for the artifact citation metadata. For each figure and table,
the [reproduction index](REPRODUCIBILITY.md) lists the relevant inputs,
commands, and expected outputs.

Third-party mathematical citations and required notices are retained.
This bundle does not itself grant a new software or data licence.
