#!/usr/bin/env python3
"""Replay exact erosion distances from the packaged finite rank tables."""
from bisect import bisect_right
from decimal import Decimal
import hashlib
import json
from math import prod
from pathlib import Path

from erosion import Series, distance

BASE = Path(__file__).resolve().parent
INPUT = BASE / "data" / "weighted-inputs.json"
EXPECTED_SHA256 = "ea91f22e110b6ce6611a0f66778429531e1d78a56b332c130d2b9cf0b088e928"
BASIS = (2, 3, 5)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rank_order(powers, value_cap=None):
    if value_cap is None:
        return prod(base ** power for base, power in zip(BASIS, powers))
    # If power >= bit_length(cap), even 2**power exceeds cap.
    # Reject it before exponentiation: some archived noisy powers are huge.
    value = 1
    for base, power in zip(BASIS, powers):
        if power >= value_cap.bit_length():
            return value_cap
        value *= base ** power
        if value >= value_cap:
            return value_cap
    return value


def prepare(case, probe, name, value_cap=None):
    births = case["compact_breakpoints_ticks"]
    scales = case["original_scales_ticks"]
    locator = case["original_stage_locator"]
    starts = case["block_start_original_stages"]
    n = len(births)
    require(n and births[0] == 0 and births == sorted(set(births))
            and n == case["block_count"], "invalid compact breakpoints")
    require(len(scales) == len(locator) == case["original_stage_count"]
            and scales == sorted(set(scales))
            and [scales[s] for s in starts] == births
            and [bisect_right(births, s) - 1 for s in scales] == locator
            and case["full_original_interval_domain_covered_per_Q"],
            "inconsistent original-stage locator")
    qdata = case["probes"][probe]
    rows = qdata["rank_prime_exponent_rows"]
    require(len(rows) == n and all(len(row) == n-i for i, row in enumerate(rows))
            and qdata["infinite_intervals"] == 0, "invalid compact rank table")
    pairs = {}
    for i, row in enumerate(rows):
        for j, powers in enumerate(row, i):
            require(len(powers) == len(BASIS)
                    and all(type(p) is int and p >= 0 for p in powers),
                    "invalid rank exponent vector")
            pairs[i, j] = rank_order(powers, value_cap)
    require(pairs[n-1, n-1] == 1, "nontrivial terminal rank")
    return Series(births, pairs, name, value_cap)


def main():
    raw = INPUT.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == EXPECTED_SHA256, "input hash mismatch")
    data = json.loads(raw)
    require(tuple(data["prime_basis"]) == BASIS
            and len(data["comparisons"]) == data["comparison_count"] == 48,
            "unexpected comparison inventory")
    cases = data["cases"]
    results = []
    seen = set()
    for row in data["comparisons"]:
        q = row["Q_internal"]
        key = (row["clean_case"], row["noisy_case"], q)
        require(key not in seen, "duplicate comparison")
        seen.add(key)
        clean_case, noisy_case = (cases[k] for k in key[:2])
        scale = row["distance_scale"]
        require(scale > 0 and all(c["distance_scale"] == scale
                    and c["probes"][q]["Q_order"] == row["Q_order"] > 1
                    for c in (clean_case, noisy_case)), "inconsistent comparison scales")
        clean = prepare(clean_case, q, "clean")
        noisy = prepare(noisy_case, q, "noisy", max(clean.pairs.values()) + 1)
        # A known valid same-vertex upper bound, not the stored answer.
        upper2 = 2 * row["delta_ticks"]
        value, certificate = distance(clean, noisy, upper2)
        require(0 <= value <= upper2
                and value == row["prior_erosion_dE_doubled_ticks"],
                "erosion differs from reference for " + str(key))
        physical = Decimal(value) / Decimal(2 * scale)
        require(physical == Decimal(row["prior_erosion_dE_physical"]),
                "physical erosion distance differs from reference")
        results.append({"clean_case": key[0], "noisy_case": key[1], "Q": q,
                        "eta": row["eta"], "seed": row["seed"],
                        "d_E_doubled_ticks": value, "d_E": str(physical),
                        "certificate": certificate})
    print(json.dumps({"status": "PASS_EROSION_REPLAY",
                      "comparisons": len(results), "results": results}, indent=2))


if __name__ == "__main__":
    main()
