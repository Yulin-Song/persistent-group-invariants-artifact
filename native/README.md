# Native invariant calculations

This directory contains the scientific workers, separate mathematical validators,
15 exact finite metrics, and 54 recorded outputs. It uses `sympy==1.14.0`.
All commands run locally; no account, scheduler, network service, or external
repository is required.

The tasks are 30 Q-size calculations (seven clean inputs with 17 target groups,
eight noisy inputs with six target groups, both presentation methods) and
24 corank calculations (four clean and eight noisy inputs, both methods).
The three additional clean corank examples are analytic examples in the paper;
they are not recorded native corank tasks.

From this directory, list the default circle tasks:

```sh
python3 -B reproduce.py
```

Check all stored mathematical certificates:

```sh
python3 -B reproduce.py --mode verify --all --output build/verification
```

Recompute all recorded invariant calculations and compare their mathematical
payloads and interval-stream digests with the references:

```sh
python3 -B reproduce.py --mode compute --all --output build/recomputed
```

For a smaller run, replace `--all` with `--case circle-cycle-24`.
Select one invariant with `--only qsize` or `--only corank`; select a method
with `--method spanning-tree` (Edge-path in the paper) or `--method morse`.
Source, input, and reference fingerprints are checked. Presentation/map
replay, subgroup-order checks, rank values, and all-interval digests remain
part of mathematical validation. Runtime measurements are not compared,
since they depend on hardware and operating system.

The supplied distance matrices are the exact experiment inputs. Sampling and
noise are documented in the main artifact README; these commands use the
frozen metrics rather than drawing new random samples.
