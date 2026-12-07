"""Shared exact input, artifact and process boundaries for noise v0.7.

Distances are frozen integer pico-units. Their last-place rounding can have a
two-unit triangle defect; this tolerance validates input only and never enters
the closed-Rips birth comparison. See qrank/NOISE_INTERFACES-v0.7.md.
"""

from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
from tempfile import NamedTemporaryFile
import time

ROOT = Path(__file__).resolve().parents[1]
DISTANCE_SCALE = 10**12
TARGETS = ("C2", "C3", "S3", "A5", "Q8", "D8")
METHODS = ("spanning-tree", "morse")
MAX_VERTICES = 64
MAX_STAGES = 2017
MAX_ARTIFACT_BYTES = 128 * 1024**2


def canonical(value):
    """The same mathematical object has the same UTF-8 bytes on both hosts."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    result = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024**2), b""):
            result.update(chunk)
    return result.hexdigest()


def _unique_fields(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON field: {key}")
        result[key] = value
    return result


def read_json(path, max_bytes=MAX_ARTIFACT_BYTES):
    with Path(path).open("rb") as stream:
        payload = stream.read(max_bytes + 1)
    if len(payload) > max_bytes:
        raise ValueError("JSON artifact exceeds its byte boundary")
    return json.loads(payload, object_pairs_hook=_unique_fields)


def write_bytes(path, payload):
    """Durable atomic replacement; a failed attempt leaves no partial artifact."""
    path = Path(path)
    if len(payload) > MAX_ARTIFACT_BYTES:
        raise ValueError("output artifact exceeds 128 MiB")
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=".noise-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        descriptor = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def write_json(path, value):
    write_bytes(path, canonical(value) + b"\n")


def validate_metric(document):
    """Validate the complete, exact schema-three closed-Rips event list."""
    fields = {"schema_version", "basepoint", "distance_scale", "distance_matrix", "scales"}
    if not isinstance(document, dict) or set(document) != fields:
        raise ValueError("expected the exact schema-three metric fields")
    if type(document["schema_version"]) is not int or document["schema_version"] != 3:
        raise ValueError("expected schema_version 3")
    if type(document["distance_scale"]) is not int or document["distance_scale"] != DISTANCE_SCALE:
        raise ValueError("distance_scale must be 10^12")
    matrix = document["distance_matrix"]
    if not isinstance(matrix, list) or not 1 <= len(matrix) <= MAX_VERTICES:
        raise ValueError("metric must have between one and 64 vertices")
    n = len(matrix)
    if any(not isinstance(row, list) or len(row) != n for row in matrix):
        raise ValueError("distance matrix must be square")
    basepoint = document["basepoint"]
    if type(basepoint) is not int or not 0 <= basepoint < n:
        raise ValueError("basepoint must be a matrix vertex")
    for i, row in enumerate(matrix):
        if any(type(value) is not int or not 0 <= value <= 10**18 for value in row):
            raise ValueError("distances must be bounded nonnegative integer pico-units")
        if row[i] != 0:
            raise ValueError("distance diagonal must be zero")
        for j in range(i):
            if row[j] <= 0 or row[j] != matrix[j][i]:
                raise ValueError("distances must be positive and exactly symmetric")
            if any(row[j] > row[k] + matrix[k][j] + 2 for k in range(n)):
                raise ValueError("distance triangle defect exceeds two pico-units")
    expected = [0, *sorted({matrix[i][j] for i in range(n) for j in range(i)})]
    scales = document["scales"]
    if (not isinstance(scales, list) or any(type(value) is not int for value in scales)
            or scales != expected or len(scales) > MAX_STAGES):
        raise ValueError("scales must contain every distinct critical event exactly once")
    return document


def source_manifest():
    """Verify the explicit portable artifact closure before returning its binding."""
    from persistent_homotopy._artifact_manifest import source_manifest as portable
    return portable()


def bound_resources():
    """Apply production child limits without raising inherited restrictions."""
    previous_soft, previous_hard = resource.getrlimit(resource.RLIMIT_CPU)
    hard = 310 if previous_hard == resource.RLIM_INFINITY else min(310, previous_hard)
    soft = min(300, hard)
    if previous_soft != resource.RLIM_INFINITY:
        soft = min(soft, previous_soft)
    resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))
    address_space = None
    if sys.platform.startswith("linux"):
        old_soft, old_hard = resource.getrlimit(resource.RLIMIT_AS)
        hard_memory = 3 * 1024**3
        if old_hard != resource.RLIM_INFINITY:
            hard_memory = min(hard_memory, old_hard)
        address_space = hard_memory if old_soft == resource.RLIM_INFINITY else min(hard_memory, old_soft)
        resource.setrlimit(resource.RLIMIT_AS, (address_space, hard_memory))
    return {"cpu_soft_limit_seconds": soft, "cpu_hard_limit_seconds": hard,
            "address_space_limit_bytes": address_space}


def runtime_record(start, limits):
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {"wall_seconds": time.monotonic() - start,
            "cpu_seconds": usage.ru_utime + usage.ru_stime,
            "user_cpu_seconds": usage.ru_utime, "system_cpu_seconds": usage.ru_stime,
            "peak_rss_bytes": int(usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)),
            **limits}


runtime = runtime_record
write_output = write_json


def utc_now():
    return datetime.now(timezone.utc).isoformat()
