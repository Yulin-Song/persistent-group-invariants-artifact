#!/usr/bin/env python3
"""Reproduce the stored invariant experiments without external accounts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

sys.dont_write_bytecode = True
BASE = Path(__file__).resolve().parent


def check_integrity():
    path = BASE / "artifact-manifest.json"
    manifest = json.loads(path.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported artifact manifest")
    for name, expected in manifest["files"].items():
        item = (BASE / name).resolve()
        if not item.is_relative_to(BASE) or not item.is_file():
            raise ValueError("missing artifact file: " + name)
        actual = hashlib.sha256(item.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError("artifact file changed: " + name)
    print(json.dumps({"integrity": "PASS", "files": len(manifest["files"])}),
          flush=True)


def run(directory, arguments, environment):
    subprocess.run([sys.executable, "-B", *arguments], cwd=BASE / directory,
                   env=environment, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--check", action="store_true",
                         help="verify integrity and all stored mathematical certificates")
    options.add_argument("--quick", action="store_true",
                         help="redraw figures and recompute weighted stability")
    options.add_argument("--native", action="store_true",
                         help="recompute and validate all 54 native tasks")
    options.add_argument("--all", action="store_true",
                         help="run quick and native reproduction")
    parser.add_argument("--output", type=Path, default=BASE / "build")
    args = parser.parse_args()
    if not any((args.check, args.quick, args.native, args.all)):
        parser.print_help()
        return
    output = args.output.resolve()
    protected = [BASE / p for p in ("native", "figures", "stability")]
    if output == BASE or any(output == p or p in output.parents for p in protected):
        parser.error("--output must not overwrite code, input data or references")
    check_integrity()
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    environment["MPLBACKEND"] = "Agg"
    environment["MPLCONFIGDIR"] = str(output / "matplotlib-cache")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        environment[name] = "1"
    output.mkdir(parents=True, exist_ok=True)
    if args.check:
        run("stability", ["verification/verify_bundle.py"], environment)
        run("native", ["reproduce.py", "--mode", "verify", "--all",
                       "--output", str(output / "certificate-replay")], environment)
    if args.quick or args.all:
        run("figures", ["regenerate.py", "--output", str(output / "figures")],
            environment)
        run("stability", ["compute_weighted.py",
                         "--output", str(output / "weighted-stability")], environment)
        run("stability", ["verification/verify_bundle.py", "--results-dir",
                         str(output / "weighted-stability")], environment)
    if args.native or args.all:
        run("native", ["reproduce.py", "--mode", "compute", "--all",
                       "--output", str(output / "native-recomputed")], environment)
    check_integrity()


if __name__ == "__main__":
    main()
