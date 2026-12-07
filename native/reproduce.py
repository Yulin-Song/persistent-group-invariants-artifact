#!/usr/bin/env python3
"""Local Q-size/corank replay; default prints a small task plan without computing."""
import argparse
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
from persistent_homotopy._artifact_manifest import source_manifest

BASE = Path(__file__).resolve().parent
IGNORED_TOP_LEVEL_METADATA = ("runtime", "runtime_details", "source_sha256")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def mathematical_payload(result):
    """Retain every rank, map, presentation, model and certificate field."""
    result = deepcopy(result)
    for key in IGNORED_TOP_LEVEL_METADATA:
        result.pop(key, None)
    result["diagram"].pop("source_bindings", None)
    return result


def rebound_reference(reference, binding):
    """Adapt only source receipts, retaining all mathematical payload fields."""
    result = deepcopy(reference)
    result["source_sha256"] = binding
    result["diagram"]["source_bindings"] = {
        name: sha(BASE / "persistent_homotopy" / name)
        for name in result["diagram"]["source_bindings"]}
    if mathematical_payload(result) != mathematical_payload(reference):
        raise ValueError("reference adaptation changed mathematical content")
    return result


def worker_command(task, output):
    metric = str(BASE / task["input"])
    method = task["method"]
    if task["kind"] == "corank":
        return [sys.executable, "-B", "-m", "corank.noise.worker", metric,
                "--method", method, "-o", str(output)]
    if task["phase"] == "clean":
        return [sys.executable, "-B", "-m", "persistent_homotopy.expanded_rank",
                metric, str(output), "--method", method]
    return [sys.executable, "-B", "-m", "persistent_homotopy.noise_rank", metric,
            "--method", method, "-o", str(output)]


def validator_command(task, output, receipt):
    metric = str(BASE / task["input"])
    if task["kind"] == "corank":
        return [sys.executable, "-B", "-m", "corank.noise.verify", metric,
                str(output), "-o", str(receipt)]
    if task["phase"] == "clean":
        return [sys.executable, "-B", "-m", "persistent_homotopy.expanded_verify",
                metric, str(output), str(receipt)]
    return [sys.executable, "-B", "-m", "persistent_homotopy.noise_verify", metric,
            str(output), "-o", str(receipt)]


def run(command):
    environment = dict(os.environ)
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        environment[name] = "1"
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    subprocess.run(command, cwd=BASE, env=environment, check=True, timeout=650)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("list", "verify", "compute"), default="list",
                        help="list only; verify replays stored certificates; compute reruns native workers")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--case", action="append", help="repeat for several cases; default circle-cycle-24")
    selection.add_argument("--all", action="store_true", help="explicitly select all 54 tasks")
    parser.add_argument("--only", choices=("qsize", "corank"))
    parser.add_argument("--method", choices=("spanning-tree", "morse", "both"), default="both")
    parser.add_argument("--output", type=Path, default=BASE / "build")
    args = parser.parse_args()
    initial_binding = source_manifest()["sha256"]
    index = read(BASE / "tasks.json")
    all_tasks = index["tasks"]
    selected = set(args.case or ["circle-cycle-24"])
    unknown = selected - {task["case"] for task in all_tasks}
    if unknown:
        parser.error("unknown case(s): " + ", ".join(sorted(unknown)))
    tasks = [t for t in all_tasks if (args.all or t["case"] in selected)
             and (not args.only or t["kind"] == args.only)
             and (args.method == "both" or t["method"] == args.method)]
    if not tasks:
        parser.error("selection has no recorded native tasks")
    plan = {"mode": args.mode, "task_count": len(tasks), "source_binding": initial_binding,
            "task_ids": [t["id"] for t in tasks],
            "analytic_corank_only": index["analytic_corank_only"]}
    print(json.dumps(plan, indent=2), flush=True)
    if args.mode == "list":
        return
    output_dir = args.output.resolve()
    protected = [BASE / n for n in ("persistent_homotopy", "corank", "data", "reference")]
    if output_dir == BASE or any(output_dir == p or p in output_dir.parents for p in protected):
        parser.error("--output must not overwrite source, inputs or references")
    output_dir.mkdir(parents=True, exist_ok=True)
    reports = []
    for task in tasks:
        before = source_manifest()["sha256"]
        metric = BASE / task["input"]
        reference_path = BASE / task["reference"]
        if before != initial_binding or sha(reference_path) != task["reference_sha256"]:
            raise ValueError("source/input/reference changed before task " + task["id"])
        input_sha = sha(metric)
        reference = read(reference_path)
        result_path = output_dir / (task["id"] + ".json")
        receipt_path = output_dir / (task["id"] + "--verification.json")
        if args.mode == "verify":
            result_path.write_text(json.dumps(rebound_reference(reference, before),
                                              separators=(",", ":")) + "\n")
        else:
            run(worker_command(task, result_path))
        result = read(result_path)
        if mathematical_payload(result) != mathematical_payload(reference):
            raise ValueError("fresh scientific payload differs: " + task["id"])
        if result["full_stream"] != reference["full_stream"]:
            raise ValueError("all-interval stream digest differs: " + task["id"])
        run(validator_command(task, result_path, receipt_path))
        if source_manifest()["sha256"] != before or sha(metric) != input_sha:
            raise ValueError("source or metric changed during task " + task["id"])
        report = {"task": task["id"], "mode": args.mode,
                  "full_mathematical_payload_equal": True, "full_stream_equal": True,
                  "independent_validator_completed": True,
                  "result_sha256": sha(result_path), "receipt_sha256": sha(receipt_path)}
        reports.append(report)
        print(json.dumps(report), flush=True)
    receipt = {**plan, "completed": len(reports), "reports": reports,
               "scope": "all selected recorded native tasks; no additional analytic corank jobs"}
    (output_dir / "reproduction-summary.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    main()
