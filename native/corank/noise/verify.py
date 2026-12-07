"""Independent certificate replay for exact original-image noisy corank.

This module never imports the corank worker. It re-reads the metric's based
maps, uses global quotient folding rather than the worker's incremental fold,
and computes abelian image ranks by independent rational elimination.
"""

import argparse
from collections import Counter
from fractions import Fraction
import hashlib
from itertools import combinations, groupby
from pathlib import Path
import time

from persistent_homotopy.noise_diagram import (
    _check_abelian, _independent_map, verify_diagram)
from persistent_homotopy.noise_verify import fold_independent

from .common import (METHODS, bound_resources, canonical, digest, file_hash,
                     read_json, runtime_record, source_manifest, validate_metric,
                     write_json)

STREAM_FORMAT = "corank-row-stream-v1"
UNRECOGNIZED = "compact presentation lacks the supported explicit free/abelian certificate"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _integer(value, minimum=0, maximum=None):
    _require(type(value) is int and value >= minimum and
             (maximum is None or value <= maximum), "invalid integer in corank certificate")
    return value


def _fields(value, required, optional=()):
    _require(isinstance(value, dict) and set(required) <= set(value) and
             set(value) <= set(required) | set(optional), "unexpected certificate fields")


def _reduce(word):
    stack = []
    for a in word:
        if stack and stack[-1] == -a:
            stack.pop()
        else:
            stack.append(a)
    return tuple(stack)


def _words(rows, generators):
    _integer(generators, 0, 2016)
    _require(isinstance(rows, (list, tuple)), "word array required")
    result, letters = [], 0
    for word in rows:
        _require(isinstance(word, (list, tuple)), "word array required")
        letters += len(word)
        _require(letters <= 20_000_000 and
                 all(type(a) is int and 1 <= abs(a) <= generators for a in word),
                 "word alphabet or replay boundary failed")
        result.append(tuple(word))
    return tuple(result)


def _substitute(words, images):
    result, charged = [], 0
    for word in words:
        stack = []
        for x in word:
            image = images[abs(x) - 1]
            charged += len(image)
            _require(charged <= 20_000_000, "independent substitution boundary exceeded")
            letters = image if x > 0 else [-a for a in reversed(image)]
            for a in letters:
                if stack and stack[-1] == -a:
                    stack.pop()
                else:
                    stack.append(a)
        result.append(tuple(stack))
    return tuple(result)


def _commuting_pair(word):
    # Independent recognition of a conjugate/cyclic basic commutator. Removing
    # inverse end letters is cyclic reduction, not a generator elimination.
    cyclic = list(word)
    while len(cyclic) > 1 and cyclic[0] == -cyclic[-1]:
        cyclic = cyclic[1:-1]
    if (len(cyclic) == 4 and cyclic[0] == -cyclic[2] and
            cyclic[1] == -cyclic[3] and abs(cyclic[0]) != abs(cyclic[1])):
        return tuple(sorted((abs(cyclic[0]), abs(cyclic[1]))))
    return None


def _validate_model(model, production=False):
    core = {"generators", "relators", "presentation_sha256", "kind", "free_rank", "corank"}
    if production:
        core |= {"block_id", "coordinates", "route", "recognition_failure"}
    kind = model.get("kind") if isinstance(model, dict) else None
    _require(kind in ("free", "abelian", "unsupported"), "unknown presentation model")
    extras = {"abelian_certificate"} if kind == "abelian" else {"reason"} if kind == "unsupported" else set()
    _fields(model, core | extras)
    d = _integer(model["generators"], 0, 2016)
    relators = _words(model["relators"], d)
    _require(model["presentation_sha256"] == digest({"generators": d,
                 "relators": [list(w) for w in relators]}), "presentation binding changed")
    if kind == "free":
        _require(not relators and type(model["free_rank"]) is int and model["free_rank"] == d
                 and type(model["corank"]) is int and model["corank"] == d,
                 "free model is not the supplied relation-free presentation")
    else:
        commuting = set(combinations(range(1, d + 1), 2)) <= {
            _commuting_pair(word) for word in relators}
        if kind == "abelian":
            _require(bool(relators) and commuting, "abelian model lacks explicit commutation")
            cert = model["abelian_certificate"]
            _fields(cert, {"relation_columns", "original_relator_column_indices",
                           "relation_column_compression", "diagonal", "left", "right",
                           "orders", "free_rank", "torsion_orders", "coordinate_convention"})
            _require(isinstance(cert["relation_columns"], list) and
                     all(isinstance(column, list) and all(type(x) is int for x in column)
                         for column in cert["relation_columns"]) and
                     isinstance(cert["original_relator_column_indices"], list) and
                     all(x is None or type(x) is int and x >= 0
                         for x in cert["original_relator_column_indices"]) and
                     isinstance(cert["orders"], list) and isinstance(cert["torsion_orders"], list) and
                     all(type(x) is int for x in cert["orders"] + cert["torsion_orders"]) and
                     cert["coordinate_convention"] == "column-v-maps-to-left-times-v" and
                     cert["relation_column_compression"] == "drop-zero-and-duplicate-columns-with-locators",
                     "Smith certificate uses an ambiguous integer or coordinate convention")
            _check_abelian({"generators": d, "relators": [list(w) for w in relators]},
                           cert)
            rank = cert["orders"].count(0)
            _require(type(model["free_rank"]) is int and model["free_rank"] == rank and
                     type(model["corank"]) is int and model["corank"] == int(rank > 0),
                     "abelian stage corank differs from its Smith free part")
        else:
            _require(bool(relators) and not commuting and model["free_rank"] is None and
                     model["corank"] is None and model["reason"] == UNRECOGNIZED,
                     "unsupported recognition is not an honest UNKNOWN")
    return d, relators


def _exponents(word, d):
    vector = [0] * d
    for a in word:
        vector[abs(a) - 1] += 1 if a > 0 else -1
    return vector


def _normal(word, model):
    if model["kind"] == "free":
        return _reduce(word)
    _require(model["kind"] == "abelian", "unsupported target has no certified normal form")
    vector = _exponents(word, model["generators"])
    cert = model["abelian_certificate"]
    values = [sum(x * y for x, y in zip(row, vector)) for row in cert["left"]]
    return tuple(x % order if order else x for x, order in zip(values, cert["orders"]))


def _rank_over_q(columns, dimension):
    """Column rank by elementary Fraction elimination, independent of Smith/SymPy."""
    basis = {}
    for column in columns:
        _require(len(column) == dimension, "rational rank column dimension changed")
        vector = [Fraction(x) for x in column]
        for pivot in range(dimension):
            if not vector[pivot]:
                continue
            if pivot in basis:
                multiplier = vector[pivot]
                vector = [x - multiplier * y for x, y in zip(vector, basis[pivot])]
            else:
                divisor = vector[pivot]
                basis[pivot] = [x / divisor for x in vector]
                break
    return len(basis)


def verify_image(words, model, proof):
    """Independently check an algebra helper proof; return its exact corank.

    For A=Z^d/<R>, rank(im W)=rank_Q([R|W])-rank_Q(R). Its torsion is
    preserved in the checked Smith coordinate columns, even when corank is 0.
    """
    _require(isinstance(model, dict), "presentation model must be an object")
    d, relators = _validate_model(model, production="block_id" in model)
    words = _words(words, d)
    _require(model["kind"] != "unsupported", "unsupported target corank is UNKNOWN")
    context = {"ambient_generators": d, "target_presentation_sha256": model["presentation_sha256"],
               "words": [list(w) for w in words]}
    _require(isinstance(proof, dict) and all(digest(proof.get(k)) == digest(v)
             for k, v in context.items()), "subgroup proof uses another target or image tuple")
    if model["kind"] == "free":
        _fields(proof, set(context) | {"kind", "corank", "free_rank", "graph", "basis",
                                      "input_letters", "proof"})
        graph, basis = fold_independent(words, d)
        rank = len(graph["edges"]) - graph["vertices"] + 1
        _require(proof["kind"] == "free-subgroup" and digest(proof["graph"]) == digest(graph),
                 "independent based Stallings graph differs")
        supplied = _words(proof["basis"], d)
        _require(sorted(supplied) == sorted(tuple(w) for w in basis),
                 "free subgroup basis differs from independent graph basis")
        _require(type(proof["corank"]) is int and proof["corank"] == rank and
                 type(proof["free_rank"]) is int and proof["free_rank"] == rank and
                 type(proof["input_letters"]) is int and
                 proof["input_letters"] == sum(len(_reduce(w)) for w in words) and
                 proof["proof"] == "complete-fold-immersion-and-E-minus-V-plus-one",
                 "free subgroup rank or certificate convention changed")
    else:
        _fields(proof, set(context) | {"kind", "corank", "free_rank", "generator_Smith_coordinates",
                                      "ambient_Smith_orders", "proof"})
        relation_columns = [_exponents(w, d) for w in relators]
        image_columns = [_exponents(w, d) for w in words]
        rank = _rank_over_q(relation_columns + image_columns, d) - _rank_over_q(relation_columns, d)
        coordinates = [list(_normal(w, model)) for w in words]
        _require(proof["kind"] == "abelian-subgroup" and
                 digest(proof["generator_Smith_coordinates"]) == digest(coordinates) and
                 digest(proof["ambient_Smith_orders"]) == digest(model["abelian_certificate"]["orders"]),
                 "abelian image lost its finite or infinite Smith coordinates")
        _require(type(proof["free_rank"]) is int and proof["free_rank"] == rank and
                 type(proof["corank"]) is int and proof["corank"] == int(rank > 0) and
                 proof["proof"] == "finite-kernel-projection-to-free-Smith-coordinates",
                 "independent rational abelian image rank differs")
    return proof["corank"]


def _same_words(left, right, model):
    return len(left) == len(right) and all(_normal(a, model) == _normal(b, model)
                                          for a, b in zip(left, right))


def _full_stream(scales, locator, rows, representative_intervals):
    """Independent group-by expansion of the complete original scalar stream."""
    n, total = len(scales), 0
    h = hashlib.sha256(canonical({"format": STREAM_FORMAT, "n": n, "scales": scales}) + b"\n")
    for i, a in enumerate(locator):
        for b, run in groupby(locator[i:]):
            length = sum(1 for _ in run)
            value = _integer(rows[a, b])
            # Bounded chunks avoid materializing a large expanded study table.
            payload = canonical(value) + b"\n"
            remaining = length
            while remaining:
                amount = min(remaining, 256)
                h.update(payload * amount)
                remaining -= amount
            total += length
    _require(total == n * (n + 1) // 2, "original interval stream is incomplete")
    return {"format": STREAM_FORMAT, "stages": n, "original_intervals": total,
            "representative_intervals": representative_intervals, "sha256": h.hexdigest()}


def verify_corank(document, result):
    """Replay every original map image, including all compressed observations."""
    started = time.monotonic()
    validate_metric(document)
    required = {"schema_version", "invariant", "method", "basepoint", "distance_scale", "scales",
                "input_sha256", "source_sha256", "diagram", "models", "block_coranks",
                "stage_coranks", "pairs", "certificates", "full_stream", "runtime"}
    _fields(result, required, {"input_file_sha256"})
    _require(type(result["schema_version"]) is int and result["schema_version"] == 1 and
             result["invariant"] == "persistent-corank-noise" and result["method"] in METHODS,
             "wrong corank result schema or invariant")
    for key in ("basepoint", "distance_scale", "scales"):
        _require(digest(result[key]) == digest(document[key]), "result changed original metric marking")
    _require(result["input_sha256"] == digest(document) and
             result["source_sha256"] == source_manifest()["sha256"], "input/source binding differs")
    _require(isinstance(result["runtime"], dict), "runtime record required")
    if "input_file_sha256" in result:
        _require(isinstance(result["input_file_sha256"], str) and len(result["input_file_sha256"]) == 64
                 and all(c in "0123456789abcdef" for c in result["input_file_sha256"]),
                 "invalid raw input file binding")
    diagram = result["diagram"]
    _require(isinstance(diagram, dict), "based diagram must be an object")
    _require(diagram.get("method") == result["method"], "diagram construction method changed")
    diagram_receipt = verify_diagram(document, diagram)
    blocks, models = diagram["blocks"], result["models"]
    count, n = len(blocks), len(document["scales"])
    _require(isinstance(models, list) and len(models) == count, "target model coverage is incomplete")
    for b, (block, model) in enumerate(zip(blocks, models)):
        _validate_model(model, production=True)
        _require(type(model["block_id"]) is int and model["block_id"] == b,
                 "target model block changed")
        native = block["method_kind"] in ("free", "abelian")
        selected = block["method_compact"] if native else block["compact"]
        _require(model["coordinates"] == ("method" if native else "canonical") and
                 model["route"] == ("method-structural" if native else "checked-canonical-target") and
                 model["recognition_failure"] == (None if native else UNRECOGNIZED),
                 "target model route hides an unverified alphabet change")
        _require(digest({"generators": model["generators"], "relators": model["relators"]}) ==
                 digest({"generators": selected["generators"], "relators": selected["relators"]}),
                 "target model is not its selected compact presentation")
        _require(model["kind"] == block["method_kind" if native else "kind"] and
                 model["kind"] in ("free", "abelian"), "unsupported target cannot certify complete corank")
    block_coranks = [model["corank"] for model in models]
    _require(digest(result["block_coranks"]) == digest(block_coranks) and
             digest(result["stage_coranks"]) == digest([block_coranks[b] for b in diagram["locator"]]),
             "original stage coranks or representative diagonal coverage changed")
    expected_pairs = [(a, b) for a in range(count) for b in range(a, count)]
    pairs, certificates = result["pairs"], result["certificates"]
    _require(isinstance(pairs, list) and len(pairs) == len(expected_pairs) and
             isinstance(certificates, list), "representative pair coverage is incomplete")
    rows, own_maps, used, routes, checked_contexts = {}, {}, set(), Counter(), set()
    model_contexts = [digest({k: v for k, v in model.items() if k not in
                             {"block_id", "coordinates", "route", "recognition_failure"}})
                      for model in models]
    for pair, (a, b) in zip(pairs, expected_pairs):
        _fields(pair, {"source_block", "target_block", "corank", "certificate_id", "coordinates",
                       "route", "recognition_failure", "own_image_words_sha256"})
        _require(type(pair["source_block"]) is int and type(pair["target_block"]) is int and
                 (pair["source_block"], pair["target_block"]) == (a, b),
                 "pairs are not the complete lexicographic upper triangle")
        value, ci = _integer(pair["corank"]), _integer(pair["certificate_id"], 0, len(certificates) - 1)
        source, target, model = blocks[a], blocks[b], models[b]
        own = _independent_map(source, target, document["basepoint"], "method", "method")
        _require(len(own) == source["method_compact"]["generators"] and
                 pair["own_image_words_sha256"] == digest([list(w) for w in own]),
                 "pair is not the actual method-source image tuple")
        own_maps[a, b] = own
        if model["coordinates"] == "method":
            words = own
        else:
            words = _substitute(own, target["to_canonical"])
            mixed = _independent_map(source, target, document["basepoint"], "method", "canonical")
            _require(_same_words(words, mixed, model), "mixed-coordinate actual map disagrees with marking")
        _require(pair["coordinates"] == ("method" if model["coordinates"] == "method" else
                                         "method-source/canonical-target") and
                 pair["route"] == model["route"] and
                 pair["recognition_failure"] == model["recognition_failure"],
                 "pair changed the target coordinate route")
        proof = certificates[ci]
        _require(isinstance(proof, dict) and digest(proof.get("words")) == digest([list(w) for w in words])
                 and proof.get("target_presentation_sha256") == model["presentation_sha256"],
                 "deduplicated proof does not bind this actual image subgroup")
        # A shared presentation can have different valid Smith transforms.
        # Reuse a proof check only in the same complete coordinate context.
        context = ci, model_contexts[b]
        if context not in checked_contexts:
            verify_image(words, model, proof)
            checked_contexts.add(context)
        used.add(ci)
        _require(type(proof.get("corank")) is int and value == proof["corank"],
                 "pair scalar is not its certified corank")
        relations = _substitute(source["method_compact"]["relators"], words)
        _require(all(not any(_normal(word, model)) for word in relations),
                 "actual image tuple does not respect a source defining relation")
        if a == b:
            identity = (tuple((g,) for g in range(1, model["generators"] + 1))
                        if model["coordinates"] == "method" else tuple(map(tuple, target["to_canonical"])))
            _require(_same_words(words, identity, model) and value == block_coranks[a],
                     "diagonal is not the identity/marking with its stage corank")
        rows[a, b] = value
        routes[pair["route"]] += 1
    _require(used == set(range(len(certificates))), "unreferenced subgroup proof")
    _require(len({digest(cert) for cert in certificates}) == len(certificates), "proof table was not deduplicated")
    for (a, b), value in rows.items():
        _require(value <= rows[a, a], "image corank exceeds its source corank")
        if b + 1 < count:
            model, target = models[b + 1], blocks[b + 1]
            composite = _substitute(own_maps[a, b], own_maps[b, b + 1])
            direct = own_maps[a, b + 1]
            if model["coordinates"] == "canonical":
                composite = _substitute(composite, target["to_canonical"])
                direct = _substitute(direct, target["to_canonical"])
            _require(_same_words(composite, direct, model), "next-target composition failed")
            _require(rows[a, b + 1] <= value, "corank increased under a target quotient")
    # For a<=b<c, induction on c-b uses the checked final adjacent map and
    # its source relations. Thus O(B^2) checks imply all longer compositions.
    stream = _full_stream(document["scales"], diagram["locator"], rows, len(expected_pairs))
    _require(digest(result["full_stream"]) == digest(stream), "complete original scalar stream differs")
    return {"schema_version": 1, "invariant": "corank-noise-validation", "kind": "group", "valid": True,
            "input_sha256": digest(document), "source_sha256": result["source_sha256"],
            "mathematical_sha256": digest({k: v for k, v in result.items() if k != "runtime"}),
            "full_stream": stream, "diagram_receipt": diagram_receipt,
            "counts": {"stages": n, "blocks": count, "representative_intervals": len(expected_pairs),
                       "original_intervals": n * (n + 1) // 2, "certificates": len(certificates),
                       "routes": dict(routes), "certificates_by_kind": dict(Counter(c["kind"] for c in certificates))},
            "proof_checks": ["metric-and-complete-diagram-reconstruction", "all-actual-method-source-image-maps",
                             "checked-mixed-target-markings", "independent-global-Stallings-folding",
                             "independent-rational-rank-mod-relation-lattice", "finite-and-infinite-Smith-coordinates",
                             "source-defining-relations", "diagonal-identities-and-stage-coranks",
                             "next-target-composition-and-quotient-laws", "complete-original-scalar-stream"],
            "runtime": runtime_record(started, {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("result")
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()
    if Path(args.output).resolve() in (Path(args.input).resolve(), Path(args.result).resolve()):
        raise ValueError("receipt must not replace the frozen input or scientific output")
    started, limits = time.monotonic(), bound_resources()
    input_binding, output_binding = file_hash(args.input), file_hash(args.result)
    source_binding = source_manifest()["sha256"]
    result = read_json(args.result)
    _require(result.get("source_sha256") == source_binding and
             result.get("input_file_sha256") == input_binding, "worker source or input file binding differs")
    receipt = verify_corank(read_json(args.input), result)
    _require(file_hash(args.input) == input_binding and file_hash(args.result) == output_binding and
             source_manifest()["sha256"] == source_binding, "frozen input, output or source changed during replay")
    receipt["input_file_sha256"], receipt["output_file_sha256"] = input_binding, output_binding
    receipt["source_sha256"] = source_binding
    receipt["runtime"] = runtime_record(started, limits)
    write_json(args.output, receipt)


if __name__ == "__main__":
    main()
