# Weighted Q-rank stability

Compute `d_B^wt(mu_Q_clean, mu_Q_noisy)`, where `mu_Q` is the nonnegative
Möbius inversion of `r_Q = log_|Q|(s_Q)`. Matching may split scalar real mass;
it is not constrained to preserve prime components. Unmatched mass can go to
the diagonal when its interval length is at most twice the matching threshold.

The inputs contain 12 metric cases, 72 weighted barcodes and 48 comparisons:
four spaces, two noise amplitudes, seed 101 and six target groups. All observed
comparisons satisfy `d_E = d_B^wt <= delta`; equality here is empirical, not a
general identity. Internally `D8` is the order-eight group, displayed as `D_4`
under the convention `|D_n| = 2n`.

Requires Python 3.10 or later; standard library only. From this directory:

```sh
python3 -B verify_integrity.py
python3 -B compute_weighted.py --output build
python3 -B verification/verify_bundle.py --results-dir build
```

To check the supplied reference certificates, omit `--results-dir build`.
The calculator writes into `build/` by default and protects data/reference
files. Generated certificates and the CSV must match the supplied reference
exactly. The independent checker verifies each matching and a strict cut at
the preceding candidate threshold; it imports no primary max-flow code.

### Recompute erosion distances

From the artifact root, run `python -B stability/compute_erosion.py`. The
original exact solver `erosion.py` and the portable adapter use the frozen
finite rank tables in `data/weighted-inputs.json`. Rank orders are decoded
from prime exponents and compared as integers (logarithm preserves their
order). The search uses the same-vertex metric bound and compares its
result with the stored distance only afterward. It prints all 48 results
and certificates as JSON, with no third-party Python packages or native
worker jobs. The weighted solver still uses erosion as a reference input.

- `data/`: exact compact rank tables, Möbius weights and physical event scales.
- `weighted_bottleneck.py`, `_flow_core.py`: scalar-mass transport/circulation.
- `reference/`: distance results, CSV and 48 matching/minimality certificates.
- `verification/`: independent arithmetic/oracle, tests and input-binding checks.
- `manuscript/`: only the weighted-stability text and table excerpts.

A mass vector `[a,b,c]` denotes `a*ln(2)+b*ln(3)+c*ln(5)`. The common positive
factor `1/ln(|Q|)` cancels within a comparison. Scalar signs are certified;
there is no weight capping or rounding. `distance2` means twice the distance
in original integer ticks. Every supplied barcode has zero essential support;
infinite endpoints are rejected rather than truncated.

The input erosion distances and metric differences are retained certified
inputs; this script does not rerun fundamental-group jobs. The separate native
computation supplement provides the upstream computations. AI tools assisted
implementation and checking; necessary manuscript disclosure remains separate.
