"""Strict artifacts and separate source boundaries for noisy corank experiments.

The accepted Q-rank implementation supplies pure input/resource helpers. Its
source hash is verified unchanged; new corank modules live in this nested
package so they do not enter the historical Q-rank source globs.
"""

import json
from math import isfinite
from pathlib import Path

from persistent_homotopy import noise_common as _old

ROOT = Path(__file__).resolve().parents[2]
METHODS = _old.METHODS
DISTANCE_SCALE = _old.DISTANCE_SCALE
MAX_VERTICES = _old.MAX_VERTICES
MAX_STAGES = _old.MAX_STAGES
MAX_ARTIFACT_BYTES = _old.MAX_ARTIFACT_BYTES
LEGACY_SOURCE_SHA256 = "7c8a39dc7d4a946fad20275e057d842b31248051cea64176918c1e59cb4a1d10"
FROZEN_ASSET_SHA256 = "00fe0b36f8afff98e128b3d1ad6c711c12c55e443e979abc4dfb1bd43fc718d0"
canonical = _old.canonical
digest = _old.digest
file_hash = _old.file_hash
write_bytes = _old.write_bytes
write_json = _old.write_json
validate_metric = _old.validate_metric
bound_resources = _old.bound_resources
runtime_record = _old.runtime_record
runtime = runtime_record
write_output = write_json
utc_now = _old.utc_now


def decode_json(payload, max_bytes=MAX_ARTIFACT_BYTES):
    """Decode one bounded byte snapshot without rereading its source file."""
    if type(max_bytes) is not int or not 0 < max_bytes <= MAX_ARTIFACT_BYTES:
        raise ValueError("invalid JSON byte boundary")
    if not isinstance(payload, (bytes, bytearray)):
        raise ValueError("JSON snapshot must be bytes")
    payload = bytes(payload)
    if len(payload) > max_bytes:
        raise ValueError("JSON artifact exceeds its byte boundary")

    def unique(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"duplicate JSON field: {key}")
            result[key] = value
        return result

    def invalid(value):
        raise ValueError(f"nonfinite JSON value: {value}")

    def finite_float(value):
        number = float(value)
        if not isfinite(number):
            invalid(value)
        return number

    return json.loads(payload, object_pairs_hook=unique,
                      parse_constant=invalid, parse_float=finite_float)


def read_json(path, max_bytes=MAX_ARTIFACT_BYTES):
    """Read at most the byte boundary plus one, then strictly decode once."""
    if type(max_bytes) is not int or not 0 < max_bytes <= MAX_ARTIFACT_BYTES:
        raise ValueError("invalid JSON byte boundary")
    with Path(path).open("rb") as stream:
        payload = stream.read(max_bytes + 1)
    return decode_json(payload, max_bytes=max_bytes)


def source_manifest():
    """Verify the explicit portable artifact closure before returning its binding."""
    from persistent_homotopy._artifact_manifest import source_manifest as portable
    return portable()
