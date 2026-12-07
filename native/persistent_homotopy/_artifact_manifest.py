"""Explicit source and frozen-input checks for the portable artifact."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("manifest path missing or outside artifact: " + name)
    return path


def source_manifest(root=None):
    root = ROOT if root is None else Path(root).resolve()
    manifest_path = root / "source-manifest.json"
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("schema_version") != 1:
        raise ValueError("unsupported portable manifest")
    files = {}
    for section in ("source_files", "input_files"):
        for name, expected in manifest[section].items():
            actual = _sha(_path(root, name))
            if actual != expected:
                raise ValueError("artifact bytes changed: " + name)
            files[name] = actual
    files["source-manifest.json"] = _sha(manifest_path)
    payload = json.dumps(files, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode()
    return {"files": files, "sha256": hashlib.sha256(payload).hexdigest()}
