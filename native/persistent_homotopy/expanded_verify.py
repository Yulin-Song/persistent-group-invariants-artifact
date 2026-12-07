"""Separate full-assignment verifier for expanded Q-rank artifacts.

This module does not call the worker, its Hom routine, or its image-order
routine.  It replays the existing independent geometric certificates,
enumerates the complete Cartesian assignment sets, propagates Cayley-graph
maps to establish Aut completeness, and assembles its own evaluation actions.
Small images are closed by BFS; large images use exact SymPy permutation
groups.  SymPy and the canonical target tables are shared trusted dependencies,
not a claim of two independent algebra systems.
"""

import argparse
from collections import deque
import hashlib
from itertools import product
from math import lcm
from pathlib import Path
import time

from sympy.combinatorics import Permutation, PermutationGroup

from .expanded_probes import TARGETS, probe_certificate
from .noise_diagram import _independent_map, verify_diagram


BFS_LIMIT = 4096
ASSIGNMENT_LIMIT = 250_000
DEGREE_LIMIT = 50_000
FORMAT = "expanded-exact-order-row-stream-v1"


def _common():
    from . import expanded_common
    return expanded_common


def _same(left, right, message):
    if _common().canonical(left) != _common().canonical(right):
        raise ValueError(message)


def _closure(table, generators):
    known = {0}
    todo = [0]
    while todo:
        x = todo.pop()
        for g in generators:
            y = table[x][g]
            if y not in known:
                known.add(y)
                todo.append(y)
    return tuple(sorted(known))


def _word(table, inverses, word, assignment):
    value = 0
    for letter in word:
        if type(letter) is not int or not 1 <= abs(letter) <= len(assignment):
            raise ValueError("invalid verifier word alphabet")
        x = assignment[abs(letter)-1]
        value = table[value][x if letter > 0 else inverses[x]]
    return value


def _automorphisms(table, generators):
    """Independent Cayley-edge propagation over every generator image tuple."""
    q, result = len(table), []
    for images in product(range(q), repeat=len(generators)):
        mapping = {0: 0}
        todo, consistent = deque([0]), True
        while todo and consistent:
            x = todo.popleft()
            for generator, image in zip(generators, images):
                y, value = table[x][generator], table[mapping[x]][image]
                if y in mapping:
                    if mapping[y] != value:
                        consistent = False
                        break
                else:
                    mapping[y] = value
                    todo.append(y)
        if not consistent or len(mapping) != q or len(set(mapping.values())) != q:
            continue
        row = tuple(mapping[i] for i in range(q))
        if any(row[table[a][b]] != table[row[a]][row[b]] for a in range(q) for b in range(q)):
            raise ValueError("Cayley propagation produced a non-homomorphism")
        result.append(row)
    return tuple(sorted(set(result)))


def _partitions(automorphisms, q, d):
    if type(d) is not int or d < 0 or q**d > ASSIGNMENT_LIMIT:
        raise ValueError("verifier complete assignment budget exceeded")
    seen, representatives, sizes, stabilizers, locator = set(), [], [], [], {}
    for row in product(range(q), repeat=d):
        if row in seen:
            continue
        index = len(representatives)
        orbit, fixed = set(), []
        for a, auto in enumerate(automorphisms):
            value = tuple(auto[x] for x in row)
            orbit.add(value)
            locator.setdefault(value, (index, a))
            if value == row:
                fixed.append(a)
        if seen.intersection(orbit) or len(orbit)*len(fixed) != len(automorphisms):
            raise ValueError("independent orbit partition overlaps")
        seen.update(orbit)
        representatives.append(row)
        sizes.append(len(orbit))
        stabilizers.append(tuple(fixed))
    if len(seen) != q**d:
        raise ValueError("independent orbit coverage is incomplete")
    cert = {"generators": d, "raw_candidate_count": q**d,
            "representatives": representatives, "orbit_sizes": sizes,
            "stabilizer_automorphisms": stabilizers,
            "coverage": "disjoint-full-Cartesian-automorphism-orbits"}
    return cert, locator


def _registry(name, certificate):
    expected = probe_certificate(name)
    _same(certificate["probe"], expected, "expanded target identity changed")
    table, inverses = expected["table"], expected["inverses"]
    q, action, generators = len(table), expected["faithful_action"], expected["generating_tuple"]
    if (table[0] != tuple(range(q)) or any(table[a][0] != a for a in range(q)) or
            any(table[table[a][b]][c] != table[a][table[b][c]]
                for a in range(q) for b in range(q) for c in range(q))):
        raise ValueError("independent target group-axiom check failed")
    if any(table[a][inverses[a]] or table[inverses[a]][a] for a in range(q)):
        raise ValueError("independent target inverse check failed")
    if len(_closure(table, generators)) != q:
        raise ValueError("independent target generators are incomplete")
    orders = []
    for a in range(q):
        x = 0
        for n in range(1, q+1):
            x = table[x][a]
            if x == 0:
                orders.append(n)
                break
    if len(orders) != q or lcm(*orders) != expected["exponent"]:
        raise ValueError("independent target exponent check failed")
    degree = len(action[0])
    if (len(set(action)) != q or any(sorted(p) != list(range(degree)) for p in action) or
            any(action[table[a][b]][x] != action[b][action[a][x]]
                for a in range(q) for b in range(q) for x in range(degree))):
        raise ValueError("independent faithful right-action check failed")
    automorphisms = _automorphisms(table, generators)
    ec = certificate["engine"]
    _same(ec["automorphisms"], automorphisms, "automorphism list is not complete")
    inverse_ids = []
    for a in automorphisms:
        inverse = tuple(a.index(i) for i in range(q))
        inverse_ids.append(automorphisms.index(inverse))
    expected_fields = {"canonical_table_kind": name, "faithful_action": action,
                       "action_degree": degree, "automorphism_inverse_ids": inverse_ids,
                       "automorphism_completeness": True,
                       "completeness_generating_tuple": generators,
                       "completeness_candidate_count": q**len(generators),
                       "automorphism_group_order": len(automorphisms)}
    for key, value in expected_fields.items():
        _same(ec[key], value, "expanded target engine certificate changed: " + key)
    if name != "A5" and ec["A5_simple_perfect_certificate"] is not None:
        raise ValueError("non-A5 target carries a simple-factor certificate")
    if name == "A5":
        def comm(a, b):
            return table[table[table[inverses[a]][inverses[b]]][a]][b]
        derived = _closure(table, [comm(a, b) for a in range(q) for b in range(q)])
        closures = [len(_closure(table, [table[table[inverses[g]][x]][g] for g in range(q)]))
                    for x in range(1, q)]
        if len(derived) != q or any(n != q for n in closures):
            raise ValueError("independent A5 simplicity/perfection proof failed")
        _same(ec["A5_simple_perfect_certificate"],
              {"nonidentity_normal_closure_orders": closures, "derived_subgroup": derived},
              "A5 target proof changed")
    return table, inverses, action, automorphisms


def _homs(table, inverses, presentation, partition):
    d, relators = presentation["generators"], presentation["relators"]
    valid = [row for row in product(range(len(table)), repeat=d)
             if all(_word(table, inverses, word, row) == 0 for word in relators)]
    valid_set = set(valid)
    accepted, rejected = [], []
    for i, row in enumerate(partition["representatives"]):
        if row in valid_set:
            accepted.append(i)
        else:
            failed = next(j for j, word in enumerate(relators) if _word(table, inverses, word, row))
            rejected.append((i, failed))
    cert = {"generators": d, "relators": relators,
            "accepted_partition_ids": accepted,
            "representatives": [partition["representatives"][i] for i in accepted],
            "orbit_sizes": [partition["orbit_sizes"][i] for i in accepted],
            "full_homomorphism_count": len(valid), "candidate_assignment_count": len(table)**d,
            "rejected_orbits_and_relator_witnesses": rejected}
    if sum(cert["orbit_sizes"]) != len(valid):
        raise ValueError("relation-satisfying Hom orbits do not cover full assignments")
    return cert, valid


def _derived_certificate(table, inverses, row):
    subgroup = _closure(table, row)
    series = [subgroup]
    while len(series[-1]) > 1:
        previous = series[-1]
        commutators = [table[table[table[inverses[a]][inverses[b]]][a]][b]
                       for a in previous for b in previous]
        derived = _closure(table, commutators)
        if derived == previous:
            break
        series.append(derived)
    return {"image_elements": subgroup, "derived_series": series,
            "solvable": len(series[-1]) == 1}


def _bfs_order(table, rows):
    """Close evaluation vectors without permutation-group routines."""
    if not rows:
        return 1
    vectors = [tuple(row[k] for row in rows) for k in range(len(rows[0]))]
    identity = (0,)*len(rows)
    known, todo = {identity}, deque([identity])
    while todo:
        x = todo.popleft()
        for vector in vectors:
            y = tuple(table[a][b] for a, b in zip(x, vector))
            if y not in known:
                known.add(y)
                if len(known) > BFS_LIMIT:
                    return None
                todo.append(y)
    return len(known)


def _image(table, inverses, action, rows, name):
    """Independently assemble faithful blocks, checking small groups by BFS."""
    q = len(table)
    d = len(rows[0]) if rows else 0
    active = [i for i, row in enumerate(rows) if any(row)]
    epi, proper_certificates = [], []
    if name == "A5":
        proper = []
        for i in active:
            cert = _derived_certificate(table, inverses, rows[i])
            if len(cert["image_elements"]) == q:
                epi.append(i)
            else:
                if not cert["solvable"]:
                    raise ValueError("independent A5 proper image is not solvable")
                proper.append(i)
                proper_certificates.append({"coordinate": i, **cert})
        active = proper
    degree = len(action[0])
    if degree*len(active) > DEGREE_LIMIT:
        raise ValueError("independent evaluation action exceeds degree boundary")
    # This assembly deliberately uses extend/loops, rather than the worker's
    # block comprehension.  Exact order still trusts SymPy Schreier--Sims.
    perms = []
    if active:
        for k in range(d):
            permutation = []
            for block, i in enumerate(active):
                permutation.extend(block*degree+x for x in action[rows[i][k]])
            perms.append(Permutation(permutation))
    proper_order = int(PermutationGroup(perms).order()) if perms else 1
    order = q**len(epi)*proper_order
    bfs = _bfs_order(table, [row for row in rows if any(row)])
    if bfs is not None and bfs != order:
        raise ValueError("independent BFS and permutation orders disagree")
    image = {"order": order, "generators": [tuple(row[k] for row in rows) for k in range(d)],
             "generator_alphabet": "compact-source", "retained_coordinates": active,
             "permutation_degree": degree*len(active),
             "algorithm": "A5-simple-proper-product" if name == "A5" else "faithful-block-schreier-sims",
             "order_certificate": {"simple_factor_count": len(epi), "epi_coordinates": epi,
                                   "proper_factor_order": proper_order,
                                   "proper_image_certificates": proper_certificates}}
    return image, bfs is not None


def verify_qrank(document, result):
    common = _common()
    start, cpu_start = time.monotonic(), time.process_time()
    common.validate_metric(document)
    source_sha, output_sha = common.source_manifest()["sha256"], common.digest(result)
    expected_fields = {"schema_version", "invariant", "rank_convention", "method", "probes",
                       "basepoint", "distance_scale", "scales", "input_sha256", "source_sha256",
                       "diagram", "pairs", "certificates", "homomorphisms", "target_certificates",
                       "full_stream", "runtime", "runtime_details"}
    if not isinstance(result, dict) or set(result) != expected_fields:
        raise ValueError("expanded worker fields differ from the exact schema-four contract")
    if (result.get("schema_version") != 4 or result.get("invariant") != "persistent-Q-rank-expanded"
            or result.get("rank_convention") != "cardinality-of-image-after-stagewise-R_Q"
            or result.get("method") not in common.METHODS or result.get("probes") != list(TARGETS)
            or result.get("input_sha256") != common.digest(document)
            or result.get("source_sha256") != source_sha):
        raise ValueError("expanded worker input/source/schema binding changed")
    for field in ("scales", "basepoint", "distance_scale"):
        _same(result[field], document[field], "expanded metric field changed")
    diagram = result["diagram"]
    if diagram["method"] != result["method"]:
        raise ValueError("expanded result and diagram methods differ")
    geometry = verify_diagram(document, diagram)
    blocks = diagram["blocks"]
    expected_pairs = [(i, j) for i in range(len(blocks)) for j in range(i, len(blocks))]
    if ([(p["source_block"], p["target_block"]) for p in result["pairs"]] != expected_pairs
            or len(result["certificates"]) != len(expected_pairs)*len(TARGETS)
            or set(result["target_certificates"]) != set(TARGETS)
            or set(result["homomorphisms"]) != set(TARGETS)
            or set(result["full_stream"]) != set(TARGETS)):
        raise ValueError("expanded probe, certificate or interval coverage changed")
    actual_words = {}
    for (i, j), pair in zip(expected_pairs, result["pairs"]):
        words = _independent_map(blocks[i], blocks[j], document["basepoint"], "method", "method")
        actual_words[i, j] = words
        if pair["route"] != "own-method-complete-all-hom":
            raise ValueError("expanded own-method route changed")
        _same(pair["image_words"], words, "actual expanded inclusion words changed")
        if set(pair["orders"]) != set(TARGETS) or set(pair["certificate_ids"]) != set(TARGETS):
            raise ValueError("expanded pair omits a required probe")
    independent_orders, profiles, used_certificates = {}, {}, set()
    bfs_checks = permutation_checks = full_assignment_checks = orbit_checks = triple_checks = 0
    for name in TARGETS:
        probe_cpu = time.process_time()
        tc = result["target_certificates"][name]
        table, inverses, action, autos = _registry(name, tc)
        homs, raw_homs, local, partitions = [], [], [], {}
        ranks = {block["method_compact"]["generators"] for block in blocks}
        if set(tc["partitions"]) != {str(d) for d in ranks}:
            raise ValueError("expanded partition ranks changed")
        for d in ranks:
            part, locator = _partitions(autos, len(table), d)
            _same(tc["partitions"][str(d)], part, "complete Cartesian orbit certificate changed")
            partitions[d] = part, locator
            orbit_checks += len(part["representatives"])
        cache = {}
        supplied = result["homomorphisms"][name]
        if len(supplied) != len(blocks):
            raise ValueError("expanded stage Hom coverage changed")
        for block, record in zip(blocks, supplied):
            p = block["method_compact"]
            key = p["generators"], tuple(map(tuple, p["relators"]))
            if key not in cache:
                cache[key] = _homs(table, inverses, p, partitions[p["generators"]][0])
                full_assignment_checks += len(table)**p["generators"]
            hom, raw = cache[key]
            _same(record, hom, "complete raw-assignment Hom check failed")
            homs.append(hom)
            raw_homs.append(raw)
            local.append({a: i for i, a in enumerate(hom["accepted_partition_ids"])})
        images, restrictions, order_cache = {}, {}, {}
        for (i, j), pair in zip(expected_pairs, result["pairs"]):
            ci = pair["certificate_ids"][name]
            if type(ci) is not int or not 0 <= ci < len(result["certificates"]) or ci in used_certificates:
                raise ValueError("expanded certificate identifier changed or repeated")
            used_certificates.add(ci)
            certificate = result["certificates"][ci]
            words = actual_words[i, j]
            _, locator = partitions[homs[i]["generators"]]
            restricted = [tuple(_word(table, inverses, word, row) for word in words)
                          for row in homs[j]["representatives"]]
            transport = []
            for row in restricted:
                global_id, auto_id = locator[row]
                if global_id not in local[i]:
                    raise ValueError("independent restriction is not a source homomorphism")
                transport.append((local[i][global_id], auto_id))
            selected = sorted({a for a, _ in transport})
            selected_rows = tuple(homs[i]["representatives"][a] for a in selected)
            # Independent path: enumerate ALL target assignments, evaluate the
            # actual map, then discard only proven Aut-equivalent coordinates.
            raw_rows = {tuple(_word(table, inverses, word, row) for word in words) for row in raw_homs[j]}
            canonical_rows = tuple(sorted({min(tuple(auto[x] for x in row) for auto in autos)
                                           for row in raw_rows}))
            if canonical_rows != selected_rows:
                raise ValueError("full-assignment and orbit restriction images differ")
            if canonical_rows not in order_cache:
                image, bfs = _image(table, inverses, action, canonical_rows, name)
                order_cache[canonical_rows] = image
                bfs_checks += int(bfs)
                permutation_checks += 1
            image = order_cache[canonical_rows]
            expected = {"probe": name, "source_block": i, "target_block": j,
                        "precomposition": transport, "selected_source_orbits": selected,
                        "actual_evaluation_generators": [tuple(row[k] for row in restricted)
                                                         for k in range(homs[i]["generators"])],
                        "image": image}
            _same(certificate, expected, "independent expanded image certificate changed")
            if type(pair["orders"][name]) is not int or pair["orders"][name] != image["order"]:
                raise ValueError("expanded numerical image order failed independent check")
            images[i, j], restrictions[i, j] = image["order"], transport
            if i == j and transport != [(a, 0) for a in range(len(homs[i]["representatives"]))]:
                raise ValueError("independent diagonal map is not identity")
        for i in range(len(blocks)):
            for j in range(i, len(blocks)):
                for k in range(j, len(blocks)):
                    for (mid, b), (src, c) in zip(restrictions[j, k], restrictions[i, k], strict=True):
                        earlier, a = restrictions[i, j][mid]
                        if earlier != src or any(autos[b][autos[a][x]] != autos[c][x]
                                                  for x in homs[i]["representatives"][src]):
                            raise ValueError("independent triple-map composition failed")
                    if images[i, j] % images[i, k] or images[j, k] % images[i, k]:
                        raise ValueError("independent interval divisibility failed")
                    triple_checks += 1
        independent_orders[name] = images
        profiles[name] = {"cpu_seconds": time.process_time()-probe_cpu,
                          "full_homomorphism_count": sum(len(rows) for rows in raw_homs),
                          "block_pairs": len(expected_pairs)}
    if used_certificates != set(range(len(result["certificates"]))):
        raise ValueError("expanded output contains unreferenced certificates")
    n = len(document["scales"])
    header = common.canonical({"format": FORMAT, "n": n, "distance_scale": document["distance_scale"],
                               "scales": document["scales"]})+b"\n"
    locator = diagram["locator"]
    for name in TARGETS:
        hashed = hashlib.sha256(header)
        count = 0
        for i in range(n):
            for j in range(i, n):
                hashed.update(common.canonical(independent_orders[name][locator[i], locator[j]])+b"\n")
                count += 1
        _same(result["full_stream"][name], {"interval_count": count, "sha256": hashed.hexdigest()},
              "expanded full original-scale stream changed")
    if common.digest(result) != output_sha or common.source_manifest()["sha256"] != source_sha:
        raise ValueError("expanded worker artifact or source changed during verification")
    mathematical = {k: v for k, v in result.items() if k not in ("runtime", "runtime_details")}
    return {"schema_version": 4, "status": "VALIDATED", "input_sha256": common.digest(document),
            "output_sha256": output_sha, "source_sha256": source_sha,
            "mathematical_sha256": common.digest(mathematical),
            "method": result["method"], "probes": list(TARGETS),
            "original_stages": n, "original_intervals_per_probe": n*(n+1)//2,
            "geometry": geometry, "full_assignment_checks": full_assignment_checks,
            "orbit_checks": orbit_checks, "independent_BFS_checks": bfs_checks,
            "independent_permutation_checks": permutation_checks,
            "triple_composition_checks": triple_checks,
            "shared_trusted_dependencies": ["canonical finite-group tables", "SymPy exact permutation algorithms"],
            "runtime": common.runtime_record(start, {}),
            "runtime_details": {"cpu_seconds": time.process_time()-cpu_start, "per_probe": profiles}}


def main(argv=None):
    common = _common()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("worker")
    parser.add_argument("output")
    args = parser.parse_args(argv)
    if Path(args.output).resolve() in {Path(args.input).resolve(), Path(args.worker).resolve()}:
        raise ValueError("expanded validation output must not replace an input")
    limits, start = common.bound_resources(), time.monotonic()
    result = verify_qrank(common.read_json(args.input), common.read_json(args.worker))
    result["runtime"] = common.runtime_record(start, limits)
    common.write_json(args.output, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
