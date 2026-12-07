"""Independent full certificate replay for schema-three Q-rank workers."""
import argparse
from collections import Counter, deque
from functools import lru_cache
import hashlib
from itertools import combinations, groupby, product
from math import gcd
from pathlib import Path
import time

from sympy import Matrix, ZZ
from sympy.matrices.normalforms import smith_normal_form
from sympy.combinatorics import Permutation, PermutationGroup

from .noise_common import (TARGETS, METHODS, canonical, digest, validate_metric,
                           read_json, write_json, file_hash, source_manifest,
                           bound_resources, runtime_record)
from .pi1 import free_reduce
from .q_rank import target_group
from .q_orbits import OrbitEngine


def _inverse(w):
    return tuple(-a for a in reversed(w))


def _words(words, rank):
    result = tuple(tuple(w) for w in words)
    if (type(rank) is not int or not 0 <= rank <= 2016
            or sum(map(len, result)) > 10_000_000
            or any(type(a) is not int or not 1 <= abs(a) <= rank
                   for w in result for a in w)):
        raise ValueError("invalid word certificate")
    return tuple(free_reduce(w) for w in result)


def _substitute(w, images):
    return free_reduce(a for x in w for a in
                       (images[x-1] if x > 0 else _inverse(images[-x-1])))


def _normal_type(presentation):
    n = presentation["generators"]
    relations = [w for w in _words(presentation["relators"], n) if w]
    if not relations:
        return "free", n
    wanted = {(i, j) for i in range(1, n+1) for j in range(i+1, n+1)}
    seen = set()
    for w in relations:
        if (len(w) != 4 or w[0] != -w[2] or w[1] != -w[3]
                or abs(w[0]) == abs(w[1])):
            return "general", None
        seen.add(tuple(sorted((abs(w[0]), abs(w[1])))))
    return ("abelian", n) if seen == wanted else ("general", None)


def expected_free_orders(rank):
    """Independent coefficient-table form of the reviewed free-order theorems."""
    if type(rank) is not int or not 0 <= rank <= 2016:
        raise ValueError("invalid free subgroup rank")
    hall = sum(coefficient*size**rank for size, coefficient in
               ((60, 1), (12, -5), (10, -6), (6, -10),
                (3, 20), (2, 60), (1, -60)))
    if hall < 0 or hall % 120:
        raise ValueError("invalid Hall count")
    epi = hall//120
    odd = (rank-1)*(1 << rank)+1
    values = {"C2": {"2": rank}, "C3": {"3": rank},
              "S3": {"2": rank, "3": odd},
              "A5": {"2": 2*epi+(rank-1)*3**rank+1,
                     "3": epi+odd, "5": epi+odd},
              "Q8": {"2": rank*(rank+3)//2},
              "D8": {"2": rank*(rank+3)//2}}
    return {q: {p: n for p, n in row.items() if n} for q, row in values.items()}


def fold_independent(words, rank):
    """Batch quotient folding, independent of the worker's adjacency-queue fold."""
    words = _words(words, rank)
    if sum(map(len, words)) > 250_000:
        raise ValueError("independent folding input exceeds boundary")
    edges, next_vertex = [], 1
    for w in words:
        start = 0
        for k, a in enumerate(w):
            end = 0 if k+1 == len(w) else next_vertex
            next_vertex += int(end != 0)
            edges.append((start, a, end))
            start = end
    parent = list(range(next_vertex))
    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v
    while True:
        destinations, changed = {}, False
        for u, a, v in edges:
            for x, label, y in ((u, a, v), (v, -a, u)):
                x, y = find(x), find(y)
                key = (x, label)
                if key in destinations:
                    old, new = find(destinations[key]), y
                    if old != new:
                        lo, hi = sorted((old, new))
                        parent[hi] = lo
                        changed = True
                else:
                    destinations[key] = y
        if not changed:
            break
    graph = {find(v): {} for v in range(next_vertex)}
    for u, a, v in edges:
        u, v = find(u), find(v)
        if a in graph[u] and graph[u][a] != v:
            raise ValueError("independent fold is nondeterministic")
        graph[u][a], graph[v][-a] = v, u
    leaves = deque(v for v in graph if v and len(graph[v]) <= 1)
    while leaves:
        v = leaves.popleft()
        if v not in graph or v == 0 or len(graph[v]) > 1:
            continue
        if graph[v]:
            ((a, u),) = graph[v].items()
            del graph[u][-a]
            if u and len(graph[u]) <= 1:
                leaves.append(u)
        del graph[v]
    labels, paths, tree = {0: 0}, {0: ()}, set()
    queue = deque([0])
    while queue:
        u = queue.popleft()
        for a, v in sorted(graph[u].items()):
            if v not in labels:
                labels[v] = len(labels)
                paths[v] = paths[u]+(a,)
                tree.add((u, a, v) if a > 0 else (v, -a, u))
                queue.append(v)
    if len(labels) != len(graph):
        raise ValueError("independent fold lost based connectivity")
    positive = sorted((u, a, v) for u, row in graph.items()
                      for a, v in row.items() if a > 0)
    basis = tuple(free_reduce(paths[u]+(a,)+_inverse(paths[v]))
                  for u, a, v in positive if (u, a, v) not in tree)
    certificate = {"basepoint": 0, "vertices": len(graph),
                   "edges": sorted((labels[u], a, labels[v]) for u, a, v in positive),
                   "edge_convention": "positive-label-unoriented-edges"}
    if len(basis) != len(positive)-len(graph)+1:
        raise ValueError("independent graph cycle rank mismatch")
    return certificate, basis


def verify_peeling(basis, rank, certificate):
    """Replay both inverse ambient changes, fixing already peeled new letters."""
    current, peeled = list(_words(basis, rank)), set()
    for operation in certificate["operations"]:
        identity = tuple((i,) for i in range(1, rank+1))
        kind = operation.get("kind")
        if kind == "conjugate_current_complement":
            stem = _words((operation["stem"],), rank)[0]
            if not stem or any(abs(a) in peeled for a in stem):
                raise ValueError("conjugation moves a peeled basis coordinate")
            old = current
            if any(len(w) < 2*len(stem) or w[:len(stem)] != stem
                   or w[-len(stem):] != _inverse(stem) for w in old):
                raise ValueError("false common conjugating stem")
            forward = tuple((i,) if i in peeled else _inverse(stem)+(i,)+stem
                            for i in range(1, rank+1))
            backward = tuple((i,) if i in peeled else stem+(i,)+_inverse(stem)
                             for i in range(1, rank+1))
            current = [w[len(stem):-len(stem)] for w in old]
            if any(_substitute(w, forward) != v or _substitute(v, backward) != w
                   for w, v in zip(old, current)):
                raise ValueError("complement conjugation inverse failed")
        elif kind == "replace_ambient_letter_and_peel":
            pivot, k = operation["pivot"], operation["word_index"]
            if (type(pivot) is not int or not 1 <= pivot <= rank or pivot in peeled
                    or type(k) is not int or not 0 <= k < len(current)):
                raise ValueError("invalid private pivot")
            counts = Counter(abs(a) for w in current for a in w)
            w = current[k]
            if counts[pivot] != 1 or tuple(operation["word"]) != w:
                raise ValueError("pivot is not private in the entire current basis")
            backward_word = _words((operation["inverse_pivot"],), rank)[0]
            forward = tuple(w if i == pivot else (i,) for i in range(1, rank+1))
            backward = tuple(backward_word if i == pivot else (i,)
                             for i in range(1, rank+1))
            current.pop(k)
            peeled.add(pivot)
        else:
            raise ValueError("unknown peeling operation")
        if any(_substitute(w, backward) != (i,) or _substitute(v, forward) != (i,)
               for i, (w, v) in enumerate(zip(forward, backward), 1)):
            raise ValueError("ambient change is not invertible")
        if any(abs(a) in peeled for w in current for a in w):
            raise ValueError("remaining subgroup uses a peeled coordinate")
    if (current or certificate.get("fully_peeled") is not True
            or type(certificate.get("peeled_count")) is not int
            or certificate.get("peeled_count") != len(peeled)):
        raise ValueError("incomplete private-letter certificate")
    return len(peeled)


def _trial_peels(basis):
    current = list(basis)
    while current:
        while all(len(w) > 1 for w in current) and all(
                w[0] == current[0][0] and w[-1] == -current[0][0] for w in current):
            current = [w[1:-1] for w in current]
        counts = Counter(abs(a) for w in current for a in w)
        private = next((a for a in sorted(counts) if counts[a] == 1), None)
        if private is None:
            return False
        current = [w for w in current if private not in map(abs, w)]
    return True


def _factors(order):
    result = {}
    for p in (2, 3, 5):
        while order % p == 0:
            result[str(p)] = result.get(str(p), 0)+1
            order //= p
    if order != 1:
        raise ValueError("unexpected prime factor")
    return result


def lattice_orders(words, rank, certificate):
    columns = []
    for w in _words(words, rank):
        columns.append(tuple(sum((1 if a > 0 else -1) for a in w if abs(a) == i)
                             for i in range(1, rank+1)))
    if tuple(map(tuple, certificate["columns"])) != tuple(columns):
        raise ValueError("abelian certificate differs from actual exponent sums")
    orders = {}
    for exponent in (2, 3, 4, 6, 30):
        vectors = [tuple(exponent if i == j else 0 for i in range(rank))
                   for j in range(rank)]+columns
        if rank == 0:
            index = 1
        elif rank == 1:
            index = 0
            for v in vectors:
                index = gcd(index, v[0])
        elif rank == 2:
            index = 0
            for a, b in combinations(vectors, 2):
                index = gcd(index, a[0]*b[1]-a[1]*b[0])
        else:
            matrix = Matrix(rank, len(vectors), lambda i, j: vectors[j][i])
            diagonal = smith_normal_form(matrix, domain=ZZ)
            index = 1
            for i in range(rank):
                index *= abs(int(diagonal[i, i]))
        index = abs(index)
        stored = certificate["lattices"][str(exponent)]
        basis = Matrix(stored["basis"]) if rank else Matrix(0, 0, [])
        if (index < 1 or type(stored["index"]) is not int or stored["index"] != index
                or (not rank and stored["basis"] != []) or basis.shape != (rank, rank)
                or abs(int(basis.det())) != index):
            raise ValueError("abelian lattice witness has a false index")
        # Equality follows from containment plus equal index; this also checks
        # the supplied HNF columns, not only the separately recomputed number.
        if rank:
            inverse = basis.inv()
            if any(not x.is_Integer for v in vectors for x in inverse*Matrix(v)):
                raise ValueError("supplied abelian basis omits an actual generator")
        orders[exponent] = _factors(exponent**rank//index)
    return {q: orders[e] for q, e in zip(TARGETS, (2, 3, 6, 30, 4, 4))}


@lru_cache(maxsize=6)
def _target_autos(name):
    target = target_group(name)
    return target, OrbitEngine(target).automorphisms


@lru_cache(maxsize=12)
def _complete_assignments(name, d):
    target, autos = _target_autos(name)
    if target.order**d > 250_000:
        raise ValueError("ALL-Hom verification exceeds explicit boundary")
    return tuple((assignment, min(tuple(a[x] for x in assignment) for a in autos))
                 for assignment in product(range(target.order), repeat=d))


def verify_all_hom(presentation, words, certificate):
    d = presentation["generators"]
    words, relations = _words(words, d), _words(presentation["relators"], d)
    if certificate["target_presentation"] != {
            "generators": d, "relators": [list(w) for w in relations]}:
        raise ValueError("fallback target presentation mismatch")
    orders = {}
    for name in TARGETS:
        target, autos = _target_autos(name)
        if target.order**d > 250_000:
            raise ValueError("ALL-Hom verification exceeds explicit boundary")
        def evaluate(w, assignment):
            value = 0
            for a in w:
                x = assignment[abs(a)-1]
                value = target.table[value][x if a > 0 else target.inverses[x]]
            return value
        selected, hom_count, accepted = set(), 0, set()
        all_orbits = set()
        for assignment, representative in _complete_assignments(name, d):
            all_orbits.add(representative)
            if any(evaluate(w, assignment) for w in relations):
                continue
            hom_count += 1
            accepted.add(representative)
            row = tuple(evaluate(w, assignment) for w in words)
            selected.add(min(tuple(a[x] for x in row) for a in autos))
        record = certificate["probes"][name]
        ids = [i for i, row in enumerate(sorted(all_orbits)) if row in accepted]
        if (record["candidate_assignments"] != target.order**d
                or record["full_homomorphism_count"] != hom_count
                or record["accepted_target_orbits"] != ids
                or tuple(map(tuple, record["selected_rows"])) != tuple(sorted(selected))):
            raise ValueError("fallback lacks complete ALL-Hom/restriction coverage")
        epi, proper = 0, []
        for row in sorted(selected):
            subgroup, pending = {0}, [0]
            for x in pending:
                for y in row:
                    z = target.table[x][y]
                    if z not in subgroup:
                        subgroup.add(z)
                        pending.append(z)
            if name == "A5" and len(subgroup) == 60:
                epi += 1
            elif any(row):
                proper.append(row)
        q = target.order
        if q*len(proper) > 100_000:
            raise ValueError("ALL-Hom verifier permutation degree exceeds boundary")
        permutations = [Permutation([block*q+target.table[x][row[j]]
                        for block, row in enumerate(proper) for x in range(q)])
                        for j in range(len(words))] if proper else []
        order = int(PermutationGroup(permutations).order()) if permutations else 1
        factors = _factors(order)
        if record["simple_factors"] != epi or record["proper_order"] != factors:
            raise ValueError("fallback factor certificate mismatch")
        if epi:
            for p, power in (("2", 2*epi), ("3", epi), ("5", epi)):
                factors[p] = factors.get(p, 0)+power
        orders[name] = factors
    return orders


def verify_image_certificate(presentation, words, certificate):
    kind, rank = _normal_type(presentation)
    if certificate["kind"] == "free-factor":
        if (kind != "free" or type(certificate["ambient_rank"]) is not int
                or certificate["ambient_rank"] != rank or type(certificate["rank"]) is not int):
            raise ValueError("free certificate lacks a free target")
        graph, basis = fold_independent(words, rank)
        if (canonical(graph) != canonical(certificate["graph"])
                or sorted(basis) != sorted(map(tuple, certificate["basis"]))):
            raise ValueError("folded certificate is not the actual generated subgroup")
        image_rank = verify_peeling(certificate["basis"], rank, certificate)
        if image_rank != len(basis) or certificate["rank"] != image_rank:
            raise ValueError("free-factor rank mismatch")
        return expected_free_orders(image_rank)
    if certificate["kind"] == "abelian-lattice":
        if (kind != "abelian" or type(certificate["ambient_rank"]) is not int
                or certificate["ambient_rank"] != rank):
            raise ValueError("lattice certificate lacks a free abelian target")
        return lattice_orders(words, rank, certificate)
    if certificate["kind"] == "bounded-all-hom":
        return verify_all_hom(presentation, words, certificate)
    raise ValueError("unknown image certificate kind")


def _recognition_failed(presentation, words):
    kind, rank = _normal_type(presentation)
    if kind == "abelian":
        return False
    if kind == "general":
        return True
    _, basis = fold_independent(words, rank)
    return not _trial_peels(basis)


def _full_stream(result):
    n = len(result["scales"])
    locator = result["diagram"]["locator"]
    b = len(result["diagram"]["blocks"])
    rows = {(p["source_block"], p["target_block"]): p["orders"] for p in result["pairs"]}
    prefix = canonical({"format": "factored-order-row-stream-v1", "n": n,
                        "scales": result["scales"]})+b"\n"
    hashes, payloads = {q: hashlib.sha256(prefix) for q in TARGETS}, {}
    count = 0
    for i in range(n):
        for target, run in groupby(locator[i:]):
            repeats = sum(1 for _ in run)
            count += repeats
            for q in TARGETS:
                order = rows[locator[i], target][q]
                key = q, tuple(sorted(order.items()))
                if key not in payloads:
                    payloads[key] = canonical(order)+b"\n"
                hashes[q].update(payloads[key]*repeats)
    if count != n*(n+1)//2:
        raise ValueError("full interval-stream coverage mismatch")
    return {"format": "factored-order-row-stream-v1", "stages": n,
            "intervals_per_probe": count, "representative_intervals": b*(b+1)//2,
            "sha256": {q: h.hexdigest() for q, h in hashes.items()}}


def verify_qrank(document, result):
    from .noise_diagram import verify_diagram, image_words
    started = time.monotonic()
    validate_metric(document)
    if (type(result.get("schema_version")) is not int or result.get("schema_version") != 3
            or result.get("invariant") != "persistent-Q-rank-noise"
            or result.get("method") not in METHODS or result.get("probes") != list(TARGETS)
            or result.get("scales") != document["scales"]
            or result.get("basepoint") != document["basepoint"]
            or result.get("distance_scale") != document["distance_scale"]
            or result.get("input_sha256") != digest(document)):
        raise ValueError("group artifact identity/input mismatch")
    diagram = result["diagram"]
    if diagram["method"] != result["method"]:
        raise ValueError("diagram method mismatch")
    verify_diagram(document, diagram)
    blocks, verified, used, routes = diagram["blocks"], {}, set(), Counter()
    expected_pairs = [(i, j) for i in range(len(blocks)) for j in range(i, len(blocks))]
    if len(result["pairs"]) != len(expected_pairs):
        raise ValueError("missing representative pairs")
    for pair, (i, j) in zip(result["pairs"], expected_pairs):
        if (type(pair["source_block"]) is not int or type(pair["target_block"]) is not int
                or (pair["source_block"], pair["target_block"]) != (i, j)):
            raise ValueError("nonlexicographic or duplicated pair")
        ci, coordinates, route = pair["certificate_id"], pair["coordinates"], pair["route"]
        if type(ci) is not int or not 0 <= ci < len(result["certificates"]):
            raise ValueError("invalid image certificate locator")
        cert_kind = result["certificates"][ci].get("kind")
        if coordinates not in ("method", "canonical"):
            raise ValueError("invalid coordinate route")
        target = blocks[j]
        if coordinates == "canonical":
            if (result["method"] != "morse" or route != "canonical-transport-structural"
                    or not pair.get("recognition_failure")):
                raise ValueError("unjustified canonical-transport fallback")
            own = image_words(diagram, i, j, coordinates="method")
            key = ("failure", j, tuple(map(tuple, own)))
            if key not in verified:
                verified[key] = _recognition_failed(target["method_compact"], own)
            if not verified[key]:
                raise ValueError("canonical fallback skipped successful own-coordinate recognition")
        elif route not in ("method-structural", "method-bounded-all-hom"):
            raise ValueError("unknown method-coordinate route")
        if ((route.endswith("structural") and cert_kind not in ("free-factor", "abelian-lattice"))
                or (route == "method-bounded-all-hom" and cert_kind != "bounded-all-hom")
                or (route == "method-structural" and pair.get("recognition_failure") is not None)):
            raise ValueError("certificate kind or failure reason disagrees with its route")
        if route == "method-bounded-all-hom":
            if pair.get("recognition_failure") not in (
                    "private-letter peeling left a residual core",
                    "own compact presentation has no structural normal form"):
                raise ValueError("ALL-Hom route lacks an explicit recognition failure")
            own = image_words(diagram, i, j, coordinates="method")
            key = ("failure", j, tuple(map(tuple, own)))
            if key not in verified:
                verified[key] = _recognition_failed(target["method_compact"], own)
            if not verified[key]:
                raise ValueError("ALL-Hom route skipped successful own-coordinate recognition")
        words = image_words(diagram, i, j, coordinates=coordinates)
        presentation = target["compact"] if coordinates == "canonical" else target["method_compact"]
        key = (ci, presentation["generators"], tuple(map(tuple, presentation["relators"])),
               tuple(map(tuple, words)))
        if key not in verified:
            verified[key] = verify_image_certificate(presentation, words, result["certificates"][ci])
        orders = verified[key]
        if set(pair["orders"]) != set(TARGETS) or pair["orders"] != orders:
            raise ValueError("incorrect exact factored interval order")
        for row in pair["orders"].values():
            if any(p not in ("2", "3", "5") or type(e) is not int or e <= 0 for p, e in row.items()):
                raise ValueError("noncanonical factored order")
        used.add(ci)
        routes[route] += 1
    if used != set(range(len(result["certificates"]))):
        raise ValueError("unreferenced image certificates")
    rows = {(p["source_block"], p["target_block"]): p["orders"] for p in result["pairs"]}
    def divides(a, b):
        return all(e <= b.get(p, 0) for p, e in a.items())
    for (i, j), values in rows.items():
        for q, value in values.items():
            if (not divides(value, rows[i, i][q]) or not divides(value, rows[j, j][q])
                    or (j+1 < len(blocks) and not divides(rows[i, j+1][q], value))
                    or (i < j and not divides(value, rows[i+1, j][q]))):
                raise ValueError("residual-image divisibility square failed")
    if result["full_stream"] != _full_stream(result):
        raise ValueError("complete original-stage rank stream mismatch")
    return {"schema_version": 3, "invariant": "noise-validation", "kind": "group",
            "valid": True, "input_sha256": digest(document),
            "source_sha256": source_manifest()["sha256"],
            "mathematical_sha256": digest({k: v for k, v in result.items() if k != "runtime"}),
            "counts": {"stages": len(document["scales"]), "blocks": len(blocks),
                       "representative_intervals": len(expected_pairs),
                       "original_intervals_per_probe": len(document["scales"])*(len(document["scales"])+1)//2,
                       "probes": 6, "certificates": len(used), "routes": dict(routes),
                       "certificates_by_kind": dict(Counter(result["certificates"][i]["kind"]
                                                            for i in used))},
            "proof_checks": ["metric-and-diagram-reconstruction", "all-actual-image-maps",
                             "independent-based-folding", "inverse-ambient-peeling",
                             "independent-lattice-indices", "bounded-ALL-Hom-coverage",
                             "all-representative-orders", "complete-original-stage-stream"],
            "runtime": runtime_record(started, {})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("result")
    parser.add_argument("-o", "--output", required=True)
    args = parser.parse_args()
    if Path(args.output).resolve() in (Path(args.input).resolve(), Path(args.result).resolve()):
        raise ValueError("receipt must not replace a frozen input or result")
    started, limits = time.monotonic(), bound_resources()
    input_binding, output_binding = file_hash(args.input), file_hash(args.result)
    source_binding = source_manifest()["sha256"]
    result = read_json(args.result)
    if (result.get("source_sha256") != source_binding
            or result.get("input_file_sha256") != input_binding):
        raise ValueError("worker source or input file binding mismatch")
    receipt = verify_qrank(read_json(args.input), result)
    if (file_hash(args.input) != input_binding or file_hash(args.result) != output_binding
            or source_manifest()["sha256"] != source_binding):
        raise ValueError("frozen input, result or source changed during verification")
    receipt["input_file_sha256"] = input_binding
    receipt["output_file_sha256"] = output_binding
    receipt["source_sha256"] = source_binding
    receipt["runtime"] = runtime_record(started, limits)
    write_json(args.output, receipt)


if __name__ == "__main__":
    main()
