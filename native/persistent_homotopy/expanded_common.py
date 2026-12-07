"""Exact artifacts and explicit source closure for the expanded Q-rank study.

The metric, JSON and child-resource primitives retain their reviewed v0.7
semantics. Only the scientific registry and dependency binding are new here.
"""

import ast
from pathlib import Path

from .noise_common import (
    canonical, digest, file_hash, read_json, write_bytes, write_json,
    validate_metric, bound_resources, runtime_record, utc_now,
)

ROOT = Path(__file__).resolve().parents[1]
TARGETS = ("C2", "C3", "C4", "C8", "C9", "S3", "D8", "D16", "D18",
           "Q8", "Dic3", "Q16", "S4", "A4", "A5", "H27", "Mod27")
METHODS = ("spanning-tree", "morse")
CYCLIC_TARGETS = ("C2", "C3", "C4", "C8", "C9")
SPECIFICATIONS = (
    "Agent.md", "requirements.txt", "qrank/expanded_pipeline.sh",
    "qrank/EXPANDED_WORKFLOW-v0.8.md", "qrank/EXPANDED_INTERFACES-v0.8.md",
    "qrank/EXPANDED_RESEARCH-v0.8.md", "qrank/expanded/README.md",
    "qrank/noise_frozen_inputs-v0.7.json", "qrank/noise_legacy_reference-v0.6.json",
    "qrank/expanded/GEOMETRY.md", "qrank/expanded/MATHEMATICS.md",
)


def mathematical_digest(document):
    """Hash mathematics and bindings, excluding all measured timing fields."""
    return digest({k: v for k, v in document.items()
                   if k not in ("runtime", "runtime_details")})


def _module_path(name, root):
    candidate = root.joinpath(*name.split("."))
    if candidate.with_suffix(".py").is_file():
        return candidate.with_suffix(".py")
    init = candidate / "__init__.py"
    return init if init.is_file() else None


def _imports(path, root):
    relative = path.relative_to(root).with_suffix("")
    parts = list(relative.parts)
    package = parts[:-1]
    for node in ast.walk(ast.parse(path.read_bytes(), filename=str(path))):
        names = []
        if isinstance(node, ast.Import):
            names = [item.name for item in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                prefix = package[:len(package) - node.level + 1]
                base = ".".join(prefix + ([node.module] if node.module else []))
            else:
                base = node.module or ""
            names = [base] + [base + "." + item.name for item in node.names]
        for name in names:
            if name and not (name == "qrank.expanded.report" or name.startswith("qrank.expanded.report.")):
                target = _module_path(name, root)
                if target is not None:
                    yield target


def _package_initializers(path, root):
    """Importing a leaf also executes every existing ancestor package init."""
    directories = path.relative_to(root).parts[:-1]
    for count in range(1, len(directories) + 1):
        initializer = root.joinpath(*directories[:count], "__init__.py")
        if initializer.is_file():
            yield initializer


def source_manifest(root=None):
    """Verify the explicit portable artifact closure before returning its binding."""
    from persistent_homotopy._artifact_manifest import source_manifest as portable
    return portable(root)
