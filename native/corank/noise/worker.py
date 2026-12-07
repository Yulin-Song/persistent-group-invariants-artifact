"""Exact corank of original based-pi1 images in the frozen noisy metrics.

Recognition is deliberately a partial algorithm: compact relation-free
presentations and presentations with explicit commutation relations have exact
normal forms. An unrecognized presentation is UNKNOWN, not a theorem that its
group is non-free. No general Makanin--Razborov implementation is claimed.
"""

import argparse
import hashlib
from itertools import combinations
from pathlib import Path
import time

from sympy import Matrix

from persistent_homotopy.corank import _smith, folded_subgroup
from persistent_homotopy.marked_paths import _commutator_pair
from persistent_homotopy.noise_diagram import build_diagram, image_words, verify_diagram
from persistent_homotopy.pi1 import free_reduce

from .common import (METHODS, bound_resources, canonical, digest, file_hash,
                     read_json, runtime_record, source_manifest, validate_metric,
                     write_json)

MAX_GENERATORS = 2016
MAX_WORD_LETTERS = 20_000_000
STREAM_FORMAT = "corank-row-stream-v1"
UNRECOGNIZED = "compact presentation lacks the supported explicit free/abelian certificate"


def _native(value):
    if isinstance(value, dict):
        return {key: _native(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_native(item) for item in value]
    return value


def _words(rows, generators):
    if type(generators) is not int or not 0 <= generators <= MAX_GENERATORS:
        raise ValueError("ambient generator count must be an integer in [0,2016]")
    if not isinstance(rows, (list, tuple)):
        raise ValueError("words must be an array")
    result, visits = [], 0
    for word in rows:
        if not isinstance(word, (list, tuple)):
            raise ValueError("a word must be an array")
        visits += len(word)
        if visits > MAX_WORD_LETTERS:
            raise ValueError("word letter boundary exceeded")
        if any(type(a) is not int or not 1 <= abs(a) <= generators for a in word):
            raise ValueError("word uses a letter outside the supplied alphabet")
        result.append(tuple(word))
    return tuple(result)


def classify_presentation(generators, relators):
    """Recognize an ALREADY COMPACT presentation without changing its alphabet.

    Explicit commutators imply the group is the abelian quotient Z^d/<R>.
    Smith coordinates retain torsion as well as the free part. A nonzero
    finitely generated abelian free part has corank ONE, whatever its rank.
    For example <a,b | a^2> (C2 * Z) is unsupported by this recognizer;
    that status is not a claim that its abstract corank is unknowable.
    """
    relators = _words(relators, generators)
    presentation = {"generators": generators, "relators": _native(relators)}
    model = {**presentation, "presentation_sha256": digest(presentation)}
    if not relators:
        return {**model, "kind": "free", "free_rank": generators, "corank": generators}
    required = set(combinations(range(1, generators + 1), 2))
    if required <= {_commutator_pair(w) for w in relators}:
        smith = _native(_smith(generators, relators))
        return {**model, "kind": "abelian", "free_rank": smith["free_rank"],
                "corank": int(smith["free_rank"] > 0), "abelian_certificate": smith}
    return {**model, "kind": "unsupported", "free_rank": None, "corank": None,
            "reason": UNRECOGNIZED}


def _coordinates(word, model):
    if model["kind"] == "free":
        return tuple(free_reduce(word))
    if model["kind"] != "abelian":
        raise ValueError("target recognition is unsupported; exact corank is UNKNOWN")
    vector = [0] * model["generators"]
    for letter in word:
        vector[abs(letter) - 1] += 1 if letter > 0 else -1
    cert = model["abelian_certificate"]
    values = [sum(a * b for a, b in zip(row, vector)) for row in cert["left"]]
    return tuple(v % order if order else v for v, order in zip(values, cert["orders"]))


def image_corank(words, model):
    """Return an exact subgroup proof in precisely model.generators coordinates.

    A folded based graph immerses into the free rose. Its fundamental group
    injects, giving the actual image rank E-V+1, including commutator subgroups
    whose image in ambient homology is zero. Abelian images instead have
    corank 0 or 1 according to whether their rational rank is zero or positive.
    """
    words = _words(words, model["generators"])
    context = {"ambient_generators": model["generators"],
               "target_presentation_sha256": model["presentation_sha256"],
               "words": _native(words)}
    if model["kind"] == "free":
        return {**_native(folded_subgroup(words)), **context}
    if model["kind"] != "abelian":
        raise ValueError("target recognition is unsupported; exact corank is UNKNOWN")
    values = [_coordinates(word, model) for word in words]
    orders = model["abelian_certificate"]["orders"]
    free = [i for i, order in enumerate(orders) if order == 0]
    matrix = Matrix(len(free), len(values), lambda i, j: values[j][free[i]])
    rank = int(matrix.rank())
    return {**context, "kind": "abelian-subgroup", "corank": int(rank > 0),
            "free_rank": rank, "generator_Smith_coordinates": _native(values),
            "ambient_Smith_orders": list(orders),
            "proof": "finite-kernel-projection-to-free-Smith-coordinates"}


def _substitute(words, images):
    """Bounded substitution, preserving the supplied source-generator tuple."""
    result, visits = [], 0
    for word in words:
        stack = []
        for letter in word:
            image = images[abs(letter) - 1]
            visits += len(image)
            if visits > MAX_WORD_LETTERS:
                raise ValueError("map substitution letter boundary exceeded")
            for a in image if letter > 0 else tuple(-x for x in reversed(image)):
                if stack and stack[-1] == -a:
                    stack.pop()
                else:
                    stack.append(a)
        result.append(tuple(stack))
    return tuple(result)


def _model_for_block(block):
    own = block["method_compact"]
    model = classify_presentation(own["generators"], own["relators"])
    coordinates, route, reason = "method", "method-structural", None
    if model["kind"] == "unsupported":
        reason = model["reason"]
        canonical_presentation = block["compact"]
        model = classify_presentation(canonical_presentation["generators"],
                                      canonical_presentation["relators"])
        if model["kind"] == "unsupported":
            raise ValueError("both compact coordinate recognizers are unsupported; exact corank is UNKNOWN")
        coordinates, route = "canonical", "checked-canonical-target"
    return {**model, "block_id": block["block_id"], "coordinates": coordinates,
            "route": route, "recognition_failure": reason}


def _selected_words(own_words, block, model):
    return (own_words if model["coordinates"] == "method" else
            _substitute(own_words, block["to_canonical"]))


def _equal_words(left, right, model):
    return len(left) == len(right) and all(
        _coordinates(a, model) == _coordinates(b, model) for a, b in zip(left, right))


def compute_corank(document, method="spanning-tree"):
    """Compute every representative image and every original-stage scalar."""
    started = time.monotonic()
    validate_metric(document)
    if method not in METHODS:
        raise ValueError("unknown pi1 construction method")
    diagram = build_diagram(document, method)
    blocks = diagram["blocks"]
    models = [_model_for_block(block) for block in blocks]
    # A checked fallback requires actual inverse marking proofs, not a claim
    # that two independently computed groups happen to have equal ranks.
    if any(model["coordinates"] == "canonical" for model in models):
        verify_diagram(document, diagram)
    pairs, certificates, indices, own_maps = [], [], {}, {}
    for a, source in enumerate(blocks):
        for b in range(a, len(blocks)):
            target, model = blocks[b], models[b]
            own = _words(image_words(diagram, a, b, coordinates="method"),
                         target["method_compact"]["generators"])
            if len(own) != source["method_compact"]["generators"]:
                raise ValueError("actual map changed the method-source generator tuple")
            own_maps[a, b] = own
            words = _selected_words(own, target, model)
            # This is a homomorphism of the ORIGINAL presented source group.
            relations = _substitute(source["method_compact"]["relators"], words)
            if any(any(_coordinates(word, model)) for word in relations):
                raise ValueError("source defining relation has a nontrivial image")
            if a == b:
                identity = (tuple((i,) for i in range(1, model["generators"] + 1))
                            if model["coordinates"] == "method" else
                            tuple(map(tuple, target["to_canonical"])))
                if not _equal_words(words, identity, model):
                    raise ValueError("diagonal map is not the checked identity marking")
            proof = image_corank(words, model)
            signature = digest(proof)
            if signature not in indices:
                indices[signature] = len(certificates)
                certificates.append(proof)
            pairs.append({"source_block": a, "target_block": b,
                          "corank": proof["corank"], "certificate_id": indices[signature],
                          "coordinates": "method" if model["coordinates"] == "method" else
                                         "method-source/canonical-target",
                          "route": model["route"],
                          "recognition_failure": model["recognition_failure"],
                          "own_image_words_sha256": digest(_native(own))})
    block_coranks = [model["corank"] for model in models]
    count = len(blocks)
    for pair in pairs:
        a, b, value = pair["source_block"], pair["target_block"], pair["corank"]
        if value > block_coranks[a] or (a == b and value != block_coranks[a]):
            raise ValueError("image/source or diagonal corank law failed")
        if b + 1 < count:
            model, target = models[b + 1], blocks[b + 1]
            composed = _substitute(own_maps[a, b], own_maps[b, b + 1])
            if not _equal_words(_selected_words(composed, target, model),
                                _selected_words(own_maps[a, b + 1], target, model), model):
                raise ValueError("adjacent-target based-map composition failed")
            if pairs[_pair_position(count, a, b + 1)]["corank"] > value:
                raise ValueError("corank increased under the target quotient map")
    # Adjacent-target composition plus induction proves every longer triple;
    # composing in own coordinates avoids mixing the fallback alphabets.
    result = {"schema_version": 1, "invariant": "persistent-corank-noise",
              "method": method, "basepoint": document["basepoint"],
              "distance_scale": document["distance_scale"], "scales": list(document["scales"]),
              "input_sha256": digest(document), "source_sha256": source_manifest()["sha256"],
              "diagram": diagram, "models": models, "block_coranks": block_coranks,
              "stage_coranks": [block_coranks[b] for b in diagram["locator"]],
              "pairs": pairs, "certificates": certificates}
    result["full_stream"] = stream_digests(result)
    result["runtime"] = runtime_record(started, {})
    return result


def _pair_position(blocks, a, b):
    return a * blocks - a * (a - 1) // 2 + b - a


def rank_at(result, i, j):
    """Query the complete original upper triangle, including compressed stages."""
    n = len(result["scales"])
    if type(i) is not int or type(j) is not int or not 0 <= i <= j < n:
        raise ValueError("rank query requires integer indices 0<=i<=j<n")
    locator = result["diagram"]["locator"]
    a, b = locator[i], locator[j]
    pair = result["pairs"][_pair_position(len(result["diagram"]["blocks"]), a, b)]
    if (pair["source_block"], pair["target_block"]) != (a, b):
        raise ValueError("representative pair coverage changed")
    value = pair["corank"]
    if type(value) is not int or value < 0:
        raise ValueError("corank must be a nonnegative integer")
    return value


def stream_digests(result):
    """Hash ALL n(n+1)/2 scalar values, not just block representatives."""
    n, blocks = len(result["scales"]), result["diagram"]["blocks"]
    h = hashlib.sha256(canonical({"format": STREAM_FORMAT, "n": n,
                                  "scales": result["scales"]}) + b"\n")
    for i in range(n):
        for b in range(result["diagram"]["locator"][i], len(blocks)):
            start, end = max(i, blocks[b]["index"]), blocks[b]["end_index"]
            repeats = end - start + 1
            if repeats <= 0:
                raise ValueError("block locator has an empty forward run")
            payload = canonical(rank_at(result, i, start)) + b"\n"
            h.update(payload * repeats)
    return {"format": STREAM_FORMAT, "stages": n, "original_intervals": n * (n + 1) // 2,
            "representative_intervals": len(result["pairs"]), "sha256": h.hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("--method", choices=METHODS, default="spanning-tree")
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()
    if Path(args.output).resolve() == Path(args.input).resolve():
        raise ValueError("output must not replace the frozen input")
    started, limits = time.monotonic(), bound_resources()
    input_binding, source_binding = file_hash(args.input), source_manifest()["sha256"]
    result = compute_corank(read_json(args.input), args.method)
    if file_hash(args.input) != input_binding or source_manifest()["sha256"] != source_binding:
        raise ValueError("input or source changed during corank calculation")
    result["input_file_sha256"] = input_binding
    result["source_sha256"] = source_binding
    result["runtime"] = runtime_record(started, limits)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
