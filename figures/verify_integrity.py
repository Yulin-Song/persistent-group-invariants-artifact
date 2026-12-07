#!/usr/bin/env python3
"""Verify this anonymous package's current files without external sources."""
from pathlib import Path
import hashlib
import json

BASE = Path(__file__).resolve().parent
IGNORED = {"build", ".venv", "__pycache__"}


def main():
    manifest = json.loads((BASE / "integrity.json").read_text())
    actual = {str(p.relative_to(BASE)): p for p in BASE.rglob("*")
              if p.is_file() and not (set(p.relative_to(BASE).parts) & IGNORED)
              and p != BASE / "integrity.json"}
    if set(actual) != set(manifest["files"]):
        raise ValueError("Package file list differs from integrity manifest")
    for name, expected in manifest["files"].items():
        if hashlib.sha256(actual[name].read_bytes()).hexdigest() != expected:
            raise ValueError("Package file hash differs: " + name)
    print(json.dumps({"status": "PASS_ANONYMOUS_PACKAGE_INTEGRITY", "files": len(actual)}))


if __name__ == "__main__":
    main()
