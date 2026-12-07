# Independent verification

`weighted_oracle.py` uses exact rational logarithm bounds and checks matching
constraints and strict predecessor cuts without importing the primary flow
implementation. Its fixed source and test hashes are in `frozen-files.json`.
The adapter also binds certificate supports and weights to the input.

From the package directory:

```sh
python3 -B verification/verify_bundle.py --results-dir build
```

The default checks `reference/`. Optional arithmetic and tiny-instance tests:

```sh
cd verification
python3 -B -m unittest test_weighted_oracle -v
```
