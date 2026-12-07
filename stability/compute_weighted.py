#!/usr/bin/env python3
"""Recompute all weighted-mu_Q bottleneck distances from frozen rank outputs."""
from decimal import Decimal
from pathlib import Path
import argparse
import csv
import hashlib
import json
import time
from weighted_bottleneck import weighted_bottleneck, FLOW_SHA256, STATS

BASE = Path(__file__).resolve().parent
INPUT = BASE / "data/weighted-inputs.json"
EXPECTED_INPUT_SHA = "ea91f22e110b6ce6611a0f66778429531e1d78a56b332c130d2b9cf0b088e928"
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
physical = lambda value, scale: str(Decimal(value) / Decimal(scale))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=BASE / "build",
                        help="Generated outputs (default: this package's build/)")
    args = parser.parse_args()
    output = args.output.resolve()
    protected = [BASE / name for name in ("reference", "data", "verification", "manuscript")]
    if output == BASE or any(output == folder or folder in output.parents for folder in protected):
        parser.error("--output must not overwrite packaged reference, input, or source files")
    output.mkdir(parents=True, exist_ok=True)
    assert sha(INPUT) == EXPECTED_INPUT_SHA
    data = json.loads(INPUT.read_text())
    assert data["comparison_count"] == 48 and data["prime_basis"] == [2, 3, 5]
    assert all(p["infinite_intervals"] == 0 for c in data["cases"].values()
               for p in c["probes"].values())
    certificates = output / "certificates"
    certificates.mkdir(exist_ok=True)
    records = []
    started = time.monotonic()
    for comparison in data["comparisons"]:
        q = comparison["Q_internal"]
        def bars(case):
            return [{"birth": b["birth_ticks"], "death": b["death_ticks"],
                     "multiplicity": {"prime_exponents": b["weight_vector"]}}
                    for b in data["cases"][case]["probes"][q]["bars"]]
        clean, noisy = bars(comparison["clean_case"]), bars(comparison["noisy_case"])
        distance2, cert = weighted_bottleneck(clean, noisy)
        dE2 = comparison["prior_erosion_dE_doubled_ticks"]
        delta = comparison["delta_ticks"]
        name = comparison["noisy_case"] + "--" + q + ".json"
        certificate_path = certificates / name
        certificate_path.write_text(json.dumps(cert, indent=2) + "\n")
        record = {**comparison, "d_B_weighted_doubled_ticks": distance2,
                  "d_B_weighted_physical": physical(distance2, 2 * comparison["distance_scale"]),
                  "d_E_equals_weighted_bottleneck": dE2 == distance2,
                  "weighted_stability_chain_pass": dE2 <= distance2 <= 2 * delta,
                  "weighted_equals_prior_ordinary_bottleneck":
                      distance2 == comparison["prior_ordinary_BQ_dB_doubled_ticks_NOT_weighted"],
                  "certificate": str(certificate_path.relative_to(output)),
                  "certificate_sha256": sha(certificate_path)}
        records.append(record)
        print(json.dumps({k: record[k] for k in
              ("prototype", "eta", "Q_internal", "d_B_weighted_physical",
               "d_E_equals_weighted_bottleneck", "weighted_stability_chain_pass")}),
              flush=True)
    result = {"status": "COMPUTED_PENDING_INDEPENDENT_VERIFICATION",
              "object": "d_B^wt(mu_Q_clean, mu_Q_noisy), Mobius of normalized r_Q",
              "definition": "splittable scalar real mass; mandatory iff length > 2 epsilon",
              "common_weight_scaling": "capacities multiplied by ln(|Q|), without changing distance",
              "arithmetic": "exact exponent vectors; certified scalar comparisons; no tolerance/capping",
              "finite_endpoints_only": True, "essential_supports_verified_zero": 72,
              "input_sha256": sha(INPUT), "solver_sha256": sha(BASE / "weighted_bottleneck.py"),
              "reused_flow_source_sha256": FLOW_SHA256,
              "comparison_count": len(records),
              "weighted_chain_pass_count": sum(r["weighted_stability_chain_pass"] for r in records),
              "erosion_equality_count": sum(r["d_E_equals_weighted_bottleneck"] for r in records),
              "same_as_prior_ordinary_distance_count":
                  sum(r["weighted_equals_prior_ordinary_bottleneck"] for r in records),
              "arithmetic_statistics": STATS, "wall_seconds": time.monotonic() - started,
              "records": records}
    (output / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    fields = ["prototype", "eta", "seed", "Q_internal", "Q_display", "Q_order",
              "prior_erosion_dE_physical", "d_B_weighted_physical", "delta_physical",
              "d_E_equals_weighted_bottleneck", "weighted_stability_chain_pass"]
    with (output / "weighted-stability.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    reference = BASE / "reference"
    assert records == json.loads((reference / "results.json").read_text())["records"]
    assert (output / "weighted-stability.csv").read_bytes() == (reference / "weighted-stability.csv").read_bytes()
    assert all((output / r["certificate"]).read_bytes() == (reference / r["certificate"]).read_bytes()
               for r in records)
    print(json.dumps({**{k: v for k, v in result.items() if k != "records"},
                      "reference_certificate_byte_matches": len(records),
                      "reference_csv_byte_match": True,
                      "reference_result_records_equal": True}), flush=True)


if __name__ == "__main__":
    main()
