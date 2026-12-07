"""Exact six-probe Q-ranks with replayable structural image certificates.

All original scales are retained. Large free quotients are stored by prime
exponents; every representative interval has a numerical order for each probe.
"""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
from itertools import combinations
from pathlib import Path
import time

from sympy import Matrix
from sympy.matrices.normalforms import hermite_normal_form
from sympy.combinatorics import Permutation, PermutationGroup

from .noise_common import (TARGETS, METHODS, canonical, digest, read_json,
                           write_json, validate_metric, source_manifest,
                           file_hash, bound_resources, runtime_record)
from .pi1 import free_reduce
from .corank import folded_subgroup
from .q_rank import target_group
from .q_orbits import OrbitEngine, generated_subgroup

MAX_ASSIGNMENTS = 250_000
MAX_PERMUTATION_DEGREE = 50_000
MAX_LETTERS = 10_000_000
EXPONENTS = dict(zip(TARGETS, (2, 3, 6, 30, 4, 4)))


class RecognitionError(ValueError):
    """A complete structural certificate was not found; never a negative theorem."""


def inverse(word):
    return tuple(-a for a in reversed(word))


def words_checked(words, rank):
    if type(rank) is not int or not 0 <= rank <= 2016:
        raise ValueError("invalid compact alphabet size")
    result = tuple(tuple(w) for w in words)
    if sum(map(len, result)) > MAX_LETTERS:
        raise ValueError("image words exceed letter boundary")
    if any(type(a) is not int or not 1 <= abs(a) <= rank
           for w in result for a in w):
        raise ValueError("invalid signed image letter")
    return tuple(free_reduce(w) for w in result)


def factor_order(order):
    if type(order) is not int or order < 1:
        raise ValueError("group order must be a positive integer")
    result = {}
    for p in (2, 3, 5):
        count = 0
        while order % p == 0:
            count += 1
            order //= p
        if count:
            result[str(p)] = count
    if order != 1:
        raise ValueError("unexpected prime in a named-probe image order")
    return result


@lru_cache(maxsize=2048, typed=True)
def _free_order(target, rank):
    if target not in TARGETS or type(rank) is not int or not 0 <= rank <= 2016:
        raise ValueError("unknown target or invalid free rank")
    n2 = 1 + (rank-1)*2**rank
    if target == "C2":
        values = {"2": rank}
    elif target == "C3":
        values = {"3": rank}
    elif target == "S3":
        values = {"2": rank, "3": n2}
    elif target in ("Q8", "D8"):
        values = {"2": 2*rank + rank*(rank-1)//2}
    else:
        epi = (60**rank - 5*12**rank - 6*10**rank - 10*6**rank
               + 20*3**rank + 60*2**rank - 60)
        if epi < 0 or epi % 120:
            raise ValueError("A5 Hall count failed exact divisibility")
        t = epi//120
        values = {"2": 2*t + 1+(rank-1)*3**rank,
                  "3": t+n2, "5": t+n2}
    return tuple((p, v) for p, v in values.items() if v)


def free_order(target, rank):
    if target not in TARGETS or type(rank) is not int or not 0 <= rank <= 2016:
        raise ValueError("unknown target or invalid free rank")
    return dict(_free_order(target, rank))


def classify_presentation(presentation):
    """Recognize only literal free or full commutator presentations here."""
    rank = presentation["generators"]
    relators = words_checked(presentation["relators"], rank)
    relators = tuple(w for w in relators if w)
    if not relators:
        return "free", rank
    pairs = set()
    for w in relators:
        if (len(w) != 4 or w[2] != -w[0] or w[3] != -w[1]
                or abs(w[0]) == abs(w[1])):
            return "general", None
        pairs.add(tuple(sorted((abs(w[0]), abs(w[1])))))
    if pairs == set(combinations(range(1, rank+1), 2)):
        return "abelian", rank
    return "general", None


def peel_basis(basis, ambient_rank):
    """Find sufficient free-factor certificates in changing ambient coordinates."""
    current = list(words_checked(basis, ambient_rank))
    if any(not w for w in current):
        raise ValueError("a free basis cannot contain an empty word")
    operations, peeled = [], set()
    while current:
        stem = []
        while all(len(w) >= 2 for w in current):
            letter = current[0][0]
            if not all(w[0] == letter and w[-1] == -letter for w in current):
                break
            stem.append(letter)
            current = [w[1:-1] for w in current]
        if stem:
            operations.append({"kind": "conjugate_current_complement", "stem": stem})
        counts = Counter(abs(a) for w in current for a in w)
        candidates = sorted(a for a, count in counts.items() if count == 1)
        if not candidates:
            raise RecognitionError("private-letter peeling left a residual core")
        pivot = candidates[0]
        k = next(k for k, w in enumerate(current) if pivot in map(abs, w))
        w = current.pop(k)
        position = next(k for k, a in enumerate(w) if abs(a) == pivot)
        u, a, v = w[:position], w[position], w[position+1:]
        backward = (inverse(u)+(pivot,)+inverse(v) if a > 0
                    else v+(-pivot,)+u)
        operations.append({"kind": "replace_ambient_letter_and_peel", "pivot": pivot,
                           "word_index": k, "word": w,
                           "inverse_pivot": free_reduce(backward)})
        peeled.add(pivot)
    return {"operations": operations, "fully_peeled": True,
            "peeled_count": len(peeled)}


def free_factor_certificate(words, ambient_rank):
    words = words_checked(words, ambient_rank)
    folded = folded_subgroup(words)
    peel = peel_basis(folded["basis"], ambient_rank)
    rank = folded["free_rank"]
    return {"kind": "free-factor", "ambient_rank": ambient_rank,
            "graph": folded["graph"], "basis": folded["basis"],
            "rank": rank, **peel}, {q: free_order(q, rank) for q in TARGETS}


def exponent_columns(words, rank):
    columns = []
    for w in words_checked(words, rank):
        vector = [0]*rank
        for a in w:
            vector[abs(a)-1] += 1 if a > 0 else -1
        columns.append(tuple(vector))
    return tuple(columns)


def abelian_certificate(words, rank):
    columns = exponent_columns(words, rank)
    witnesses, orders = {}, {}
    for exponent in sorted(set(EXPONENTS.values())):
        matrix = Matrix(rank, rank+len(columns), lambda i, j:
                        (exponent if i == j else 0) if j < rank else columns[j-rank][i])
        basis = hermite_normal_form(matrix)
        index = abs(int(basis.det())) if rank else 1
        if index < 1 or exponent**rank % index:
            raise ValueError("invalid abelian image lattice index")
        witnesses[str(exponent)] = {"basis": [[int(x) for x in row]
                                              for row in basis.tolist()], "index": index}
        orders[exponent] = factor_order(exponent**rank//index)
    return {"kind": "abelian-lattice", "ambient_rank": rank,
            "columns": columns, "lattices": witnesses}, {q: orders[EXPONENTS[q]] for q in TARGETS}


@lru_cache(maxsize=6)
def _engine(name):
    target = target_group(name)
    return target, OrbitEngine(target)


def _eval(word, assignment, target):
    value = 0
    for a in word:
        x = assignment[abs(a)-1]
        value = target.table[value][x if a > 0 else target.inverses[x]]
    return value


def bounded_all_hom(presentation, words):
    """Complete bounded fallback, including non-free/nonabelian targets."""
    d = presentation["generators"]
    relators = words_checked(presentation["relators"], d)
    words = words_checked(words, d)
    certificates, orders = {}, {}
    for name in TARGETS:
        target, engine = _engine(name)
        if target.order**d > MAX_ASSIGNMENTS:
            raise RecognitionError("required ALL-Hom fallback exceeds assignment boundary")
        partition = engine.partition(d)
        rows, accepted, hom_count = set(), [], 0
        for k, assignment in enumerate(partition.representatives):
            if any(_eval(w, assignment, target) for w in relators):
                continue
            accepted.append(k)
            hom_count += partition.sizes[k]
            row = tuple(_eval(w, assignment, target) for w in words)
            rows.add(min(tuple(a[x] for x in row) for a in engine.automorphisms))
        epi, proper = 0, []
        for row in sorted(rows):
            if not any(row):
                continue
            if name == "A5" and len(generated_subgroup(target.table, row)) == 60:
                epi += 1
            else:
                proper.append(row)
        degree = len(proper)*len(engine.action[0])
        if degree > MAX_PERMUTATION_DEGREE:
            raise RecognitionError("required ALL-Hom fallback exceeds permutation boundary")
        action_degree = len(engine.action[0])
        permutations = [Permutation([block*action_degree+engine.action[row[j]][x]
                        for block, row in enumerate(proper) for x in range(action_degree)])
                        for j in range(len(words))] if proper else []
        order = int(PermutationGroup(permutations).order()) if permutations else 1
        factors = factor_order(order)
        if epi:
            for p, n in (("2", 2*epi), ("3", epi), ("5", epi)):
                factors[p] = factors.get(p, 0)+n
        orders[name] = factors
        certificates[name] = {"candidate_assignments": target.order**d,
                              "accepted_target_orbits": accepted,
                              "full_homomorphism_count": hom_count,
                              "selected_rows": sorted(rows), "simple_factors": epi,
                              "proper_order": factor_order(order)}
    return {"kind": "bounded-all-hom", "target_presentation": {
                "generators": d, "relators": [list(w) for w in relators]},
            "probes": certificates}, orders


def _structural(presentation, words):
    kind, rank = classify_presentation(presentation)
    if kind == "free":
        return free_factor_certificate(words, rank)
    if kind == "abelian":
        return abelian_certificate(words, rank)
    raise RecognitionError("own compact presentation has no structural normal form")


def compute_qrank(document, method="spanning-tree"):
    from .noise_diagram import build_diagram, image_words
    started = time.monotonic()
    validate_metric(document)
    if method not in METHODS:
        raise ValueError("unknown pi1 method")
    diagram = build_diagram(document, method=method)
    certificates, cache, pairs, failures, certificate_ids = [], {}, [], {}, {}
    def obtain(presentation, words, fallback=False):
        words = tuple(map(tuple, words))
        key = (fallback, presentation["generators"],
               tuple(map(tuple, presentation["relators"])), words)
        if key in failures:
            raise RecognitionError(failures[key])
        if key not in cache:
            try:
                cert, orders = (bounded_all_hom(presentation, words) if fallback
                                else _structural(presentation, words))
            except RecognitionError as exc:
                failures[key] = str(exc)
                raise
            signature = digest(cert)
            if signature not in certificate_ids:
                certificate_ids[signature] = len(certificates)
                certificates.append(cert)
            cache[key] = certificate_ids[signature], orders
        return cache[key]
    for i, source in enumerate(diagram["blocks"]):
        for j in range(i, len(diagram["blocks"])):
            target = diagram["blocks"][j]
            own_words = image_words(diagram, i, j, coordinates="method")
            presentation = target["method_compact"]
            route, reason, coordinates = "method-structural", None, "method"
            try:
                ci, orders = obtain(presentation, own_words)
            except RecognitionError as exc:
                reason = str(exc)
                if method == "morse":
                    coordinates = "canonical"
                    words = image_words(diagram, i, j, coordinates="canonical")
                    route = "canonical-transport-structural"
                    try:
                        ci, orders = obtain(target["compact"], words)
                    except RecognitionError:
                        coordinates, route = "method", "method-bounded-all-hom"
                        ci, orders = obtain(presentation, own_words, fallback=True)
                else:
                    route = "method-bounded-all-hom"
                    ci, orders = obtain(presentation, own_words, fallback=True)
            pairs.append({"source_block": i, "target_block": j, "orders": orders,
                          "certificate_id": ci, "route": route,
                          "recognition_failure": reason, "coordinates": coordinates})
    result = {"schema_version": 3, "invariant": "persistent-Q-rank-noise",
              "method": method, "probes": list(TARGETS), "basepoint": document["basepoint"],
              "distance_scale": document["distance_scale"], "scales": document["scales"],
              "input_sha256": digest(document), "diagram": diagram,
              "pairs": pairs, "certificates": certificates,
              "source_sha256": source_manifest()["sha256"]}
    result["full_stream"] = stream_digests(result)
    result["runtime"] = runtime_record(started, {})
    return result


def _pair(result, source_block, target_block):
    count = len(result["diagram"]["blocks"])
    position = source_block*count-source_block*(source_block-1)//2+target_block-source_block
    pair = result["pairs"][position]
    if (pair["source_block"], pair["target_block"]) != (source_block, target_block):
        raise ValueError("representative pairs lack complete lexicographic coverage")
    return pair


def rank_at(result, target, source_stage, target_stage):
    count = len(result["scales"])
    if (target not in TARGETS or type(source_stage) is not int or type(target_stage) is not int
            or not 0 <= source_stage <= target_stage < count):
        raise ValueError("rank query outside the forward diagram")
    locator = result["diagram"]["locator"]
    return dict(_pair(result, locator[source_stage], locator[target_stage])["orders"][target])


def stream_digests(result):
    """Hash every expanded order, using exact repeated-byte runs, not sampling.

    Stream = canonical({format,n,scales}) + newline, followed by one canonical
    factored order + newline for each lexicographic original i<=j pair. Integer
    stage positions are implicit in that fixed complete ordering.
    """
    n = len(result["scales"])
    blocks, locator = result["diagram"]["blocks"], result["diagram"]["locator"]
    if len(locator) != n:
        raise ValueError("full-stage locator length mismatch")
    if len(result["pairs"]) != len(blocks)*(len(blocks)+1)//2:
        raise ValueError("missing representative intervals")
    header = canonical({"format": "factored-order-row-stream-v1", "n": n,
                        "scales": result["scales"]})+b"\n"
    hashes = {q: hashlib.sha256(header) for q in TARGETS}
    encoded = {}
    for i in range(n):
        a = locator[i]
        for b in range(a, len(blocks)):
            start, end = max(i, blocks[b]["index"]), blocks[b]["end_index"]
            repeats = end-start+1
            if repeats <= 0:
                continue
            pair = _pair(result, a, b)
            for q in TARGETS:
                key = (q, tuple(sorted(pair["orders"][q].items())))
                if key not in encoded:
                    encoded[key] = canonical(pair["orders"][q])+b"\n"
                payload = encoded[key]
                hashes[q].update(payload*repeats)
    return {"format": "factored-order-row-stream-v1", "stages": n,
            "intervals_per_probe": n*(n+1)//2,
            "representative_intervals": len(result["pairs"]),
            "sha256": {q: h.hexdigest() for q, h in hashes.items()}}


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
    result = compute_qrank(read_json(args.input), args.method)
    if file_hash(args.input) != input_binding or source_manifest()["sha256"] != source_binding:
        raise ValueError("input or source changed during group calculation")
    result["input_file_sha256"] = input_binding
    result["source_sha256"] = source_binding
    result["runtime"] = runtime_record(started, limits)
    write_json(args.output, result)


if __name__ == "__main__":
    main()
