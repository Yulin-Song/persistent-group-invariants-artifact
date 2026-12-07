#!/usr/bin/env python3
"""Check portable results with the unchanged independent certificate verifier."""
import argparse
import hashlib
import json
from pathlib import Path
from weighted_oracle import BASIS, verify_certificate
from _export_checks import canonical_export_bars, zero_adapter

BASE = Path(__file__).resolve().parents[1]
sha = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=BASE / "reference")
    args = parser.parse_args()
    result_dir = args.results_dir.resolve()
    freeze = json.loads((BASE / "verification/frozen-files.json").read_text())
    for name, digest in freeze["files"].items():
        require(sha(BASE / "verification" / name) == digest, "frozen verifier changed: " + name)
    audit = json.loads((BASE / "reference/local-checks.json").read_text())
    require(sha(BASE / "data/weighted-inputs.json") == audit["reference_hashes"]["weighted-inputs.json"],
            "bundled input hash differs")
    for name in ("results.json", "weighted-stability.csv"):
        require(sha(BASE / "reference" / name) == audit["reference_hashes"][name], "reference hash differs")
    inputs = json.loads((BASE / "data/weighted-inputs.json").read_text())
    results = json.loads((result_dir / "results.json").read_text())
    reference = json.loads((BASE / "reference/results.json").read_text())
    require(results["input_sha256"] == sha(BASE / "data/weighted-inputs.json"), "result input binding differs")
    require(results["records"] == reference["records"], "result records differ from accepted reference")
    records = results["records"]
    require(len(records) == len(inputs["comparisons"]) == 48, "comparison count differs")
    require(inputs["prime_basis"] == list(BASIS), "prime basis differs")
    require(all(probe["infinite_intervals"] == 0 for case in inputs["cases"].values()
                for probe in case["probes"].values()), "essential support must be empty")
    identities = ("prototype", "eta", "seed", "Q_internal", "clean_case", "noisy_case")
    expected = {tuple(r[k] for k in identities): r for r in inputs["comparisons"]}
    seen = set()
    for row in records:
        key = tuple(row[k] for k in identities)
        require(key in expected and key not in seen, "missing or duplicate comparison")
        seen.add(key)
        require(all(row[k] == v for k, v in expected[key].items()), "comparison metadata differs")
        path = (result_dir / row["certificate"]).resolve()
        require(path.is_relative_to(result_dir), "certificate escapes result directory")
        require(sha(path) == row["certificate_sha256"], "certificate hash differs")
        require(path.read_bytes() == (BASE / "reference" / row["certificate"]).read_bytes(),
                "certificate differs from accepted reference")
        cert = json.loads(path.read_text())
        require(cert["object"] == "weighted_mu_Q" and cert["prime_basis"] == list(BASIS), "wrong object")
        for role in ("clean", "noisy"):
            case = inputs["cases"][row[role + "_case"]]
            probe = case["probes"][row["Q_internal"]]
            require(case["distance_scale"] == row["distance_scale"] and probe["Q_order"] == row["Q_order"],
                    "scale or target order differs")
            require(cert[role + "_bars"] == canonical_export_bars(probe["bars"]),
                    "certificate support differs from input")
        verify_certificate({"basis": list(BASIS), "Q_order": row["Q_order"],
                            "threshold2": row["d_B_weighted_doubled_ticks"],
                            "certificate": zero_adapter(cert)})
        require(row["prior_erosion_dE_doubled_ticks"] <= row["d_B_weighted_doubled_ticks"] <= 2*row["delta_ticks"],
                "weighted stability chain failed")
    require(seen == set(expected), "not all comparisons were checked")
    require((result_dir / "weighted-stability.csv").read_bytes() == (BASE / "reference/weighted-stability.csv").read_bytes(),
            "CSV differs from accepted reference")
    print(json.dumps({"status": "PASS_PORTABLE_INDEPENDENT_CERTIFICATE_VERIFICATION",
                      "comparison_count": len(records), "certificate_pass_count": len(records),
                      "reference_certificate_byte_matches": len(records), "reference_csv_byte_match": True,
                      "reference_result_records_equal": True, "frozen_oracle_unchanged": True,
                      "weighted_chain_pass_count": len(records),
                      "scope": "Bundled inputs, exact weighted matching and predecessor-cut certificates; no new invariant jobs."}, indent=2))


if __name__ == "__main__":
    main()
