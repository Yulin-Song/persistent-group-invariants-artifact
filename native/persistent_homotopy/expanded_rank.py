"""Exact all-scale Q-ranks for the seventeen-probe expansion.

Stage coordinates contain ALL relation-satisfying homomorphisms, compressed
only by a complete postcomposition automorphism partition.  For an inclusion
G_i -> G_j, restrict every G_j -> Q along the actual based inclusion words.
The resulting evaluation subgroup has kernel equal to the induced residual
kernel, hence its order is precisely |im(R_Q(G_i) -> R_Q(G_j))|.

The existing based VR/Morse/Tietze machinery is reused unchanged.  Both
methods are evaluated in their own compact coordinates.  No topology label
or expected-answer array is an input to this module.
"""

import argparse
import hashlib
import json
from pathlib import Path
import time

from .expanded_probes import TARGETS, orbit_engine, probe, probe_certificate
from .noise_diagram import build_diagram, image_words
from .q_rank import MAX_WORD_VISITS, _WordBudget, _validated_words


FORMAT = "expanded-exact-order-row-stream-v1"


def _common():
    # The explicit closure is owned by expanded_common; importing a probe
    # constructor must not require every candidate/report file to exist.
    from . import expanded_common
    return expanded_common


def _native(value):
    return json.loads(json.dumps(value, separators=(",", ":")))


def _stage_hom(presentation, name, budget):
    """Complete orbit coverage, including nonsurjections and the trivial map."""
    engine, target = orbit_engine(name), probe(name).target
    d = presentation["generators"]
    partition = engine.partition(d)
    accepted, rejected = [], []
    relators = _validated_words(presentation["relators"], d)
    for i, assignment in enumerate(partition.representatives):
        witness = next((j for j, word in enumerate(relators)
                        if budget.evaluate(word, assignment, target) != 0), None)
        if witness is None:
            accepted.append(i)
        else:
            rejected.append((i, witness))
    return {"generators": d, "relators": relators,
            "accepted_partition_ids": accepted,
            "representatives": tuple(partition.representatives[i] for i in accepted),
            "orbit_sizes": tuple(partition.sizes[i] for i in accepted),
            "full_homomorphism_count": sum(partition.sizes[i] for i in accepted),
            "candidate_assignment_count": partition.states,
            "rejected_orbits_and_relator_witnesses": rejected}


def presentation_image(generators, relators, words, name):
    """Small algebra oracle API for a prescribed presentation and word image.

    This helper does not claim that a VR stage has the supplied presentation.
    It supports independently predicted cyclic and torsion regression checks.
    """
    target, engine = probe(name).target, orbit_engine(name)
    budget = _WordBudget()
    words = _validated_words(words, generators)
    hom = _stage_hom({"generators": generators, "relators": relators}, name, budget)
    rows = {tuple(budget.evaluate(tuple(word), assignment, target) for word in words)
            for assignment in hom["representatives"]}
    selected = sorted({min(tuple(a[x] for x in row) for a in engine.automorphisms)
                       for row in rows})
    return {"order": engine.evaluation_image(selected)["order"],
            "homomorphism_count": hom["full_homomorphism_count"],
            "hom_orbits": len(hom["representatives"])}


def _pair(result, a, b):
    count = len(result["diagram"]["blocks"])
    position = a*count - a*(a-1)//2 + b-a
    pair = result["pairs"][position]
    if (pair["source_block"], pair["target_block"]) != (a, b):
        raise ValueError("expanded pair coverage or order changed")
    return pair


def rank_at(result, target, source_stage, target_stage):
    n = len(result["scales"])
    if (target not in TARGETS or type(source_stage) is not int or type(target_stage) is not int
            or not 0 <= source_stage <= target_stage < n):
        raise ValueError("expanded rank query outside the forward diagram")
    locator = result["diagram"]["locator"]
    value = _pair(result, locator[source_stage], locator[target_stage])["orders"][target]
    if type(value) is not int or value < 1:
        raise ValueError("expanded image order must be a positive exact integer")
    return value


def stream_digests(result):
    """Hash every original i<=j order, including repeated locator blocks."""
    common = _common()
    n = len(result["scales"])
    if len(result["pairs"]) != len(result["diagram"]["blocks"])*(len(result["diagram"]["blocks"])+1)//2:
        raise ValueError("expanded block-pair coverage is incomplete")
    header = common.canonical({"format": FORMAT, "n": n,
                               "distance_scale": result["distance_scale"],
                               "scales": result["scales"]}) + b"\n"
    hashes = {name: hashlib.sha256(header) for name in TARGETS}
    for i in range(n):
        for j in range(i, n):
            for name in TARGETS:
                hashes[name].update(common.canonical(rank_at(result, name, i, j)) + b"\n")
    return {name: {"interval_count": n*(n+1)//2, "sha256": hashes[name].hexdigest()}
            for name in TARGETS}


def compute_qrank(document, method="spanning-tree"):
    """Compute every probe and every original interval, failing on any gap."""
    common = _common()
    start = time.monotonic()
    common.validate_metric(document)
    if method not in common.METHODS:
        raise ValueError("unknown expanded fundamental-group method")
    input_sha = common.digest(document)
    source_sha = common.source_manifest()["sha256"]
    setup_cpu, setup_wall = time.process_time(), time.monotonic()
    diagram = build_diagram(document, method=method)
    blocks = diagram["blocks"]
    pairs = [{"source_block": i, "target_block": j,
              "image_words": image_words(diagram, i, j, coordinates="method"),
              "route": "own-method-complete-all-hom", "orders": {}, "certificate_ids": {}}
             for i in range(len(blocks)) for j in range(i, len(blocks))]
    shared = {"cpu_seconds": time.process_time()-setup_cpu,
              "wall_seconds": time.monotonic()-setup_wall,
              "diagram_blocks": len(blocks), "original_stages": len(document["scales"])}
    homomorphisms, target_certificates, certificates, profiles = {}, {}, [], {}
    for name in TARGETS:
        probe_cpu, probe_wall = time.process_time(), time.monotonic()
        setup = time.process_time()
        engine, target = orbit_engine(name), probe(name).target
        target_setup_cpu = time.process_time()-setup
        cache_before = engine.cache_hits
        budget = _WordBudget()
        stage_cache, homs = {}, []
        for block in blocks:
            presentation = block["method_compact"]
            key = (presentation["generators"], tuple(map(tuple, presentation["relators"])))
            if key not in stage_cache:
                stage_cache[key] = _stage_hom(presentation, name, budget)
            homs.append(stage_cache[key])
        homomorphisms[name] = homs
        local = [{global_id: k for k, global_id in enumerate(h["accepted_partition_ids"])}
                 for h in homs]
        by_pair, max_degree = {}, 0
        for pair in pairs:
            i, j = pair["source_block"], pair["target_block"]
            source, destination = homs[i], homs[j]
            partition = engine.partition(source["generators"])
            restrictions, actual_rows = [], []
            for assignment in destination["representatives"]:
                row = tuple(budget.evaluate(word, assignment, target) for word in pair["image_words"])
                global_id, auto_id = partition.locate(row, target.order)
                if global_id not in local[i]:
                    raise ValueError("actual inclusion does not restrict to a source homomorphism")
                source_id = local[i][global_id]
                if tuple(engine.automorphisms[auto_id][x] for x in source["representatives"][source_id]) != row:
                    raise ValueError("expanded orbit transporter failed")
                restrictions.append((source_id, auto_id))
                actual_rows.append(row)
            selected = sorted({a for a, _ in restrictions})
            image = engine.evaluation_image(tuple(source["representatives"][a] for a in selected))
            actual_generators = tuple(tuple(row[k] for row in actual_rows)
                                      for k in range(source["generators"]))
            cert = {"probe": name, "source_block": i, "target_block": j,
                    "precomposition": restrictions, "selected_source_orbits": selected,
                    "actual_evaluation_generators": actual_generators, "image": image}
            pair["certificate_ids"][name] = len(certificates)
            pair["orders"][name] = image["order"]
            certificates.append(cert)
            by_pair[i, j] = cert
            max_degree = max(max_degree, image["permutation_degree"])
            if i == j and restrictions != [(a, 0) for a in range(len(source["representatives"]))]:
                raise ValueError("expanded diagonal precomposition is not identity")
        triples = 0
        for i in range(len(blocks)):
            source_rows = homs[i]["representatives"]
            for j in range(i, len(blocks)):
                first = by_pair[i, j]["precomposition"]
                for k in range(j, len(blocks)):
                    second, direct = by_pair[j, k]["precomposition"], by_pair[i, k]["precomposition"]
                    for (middle_id, b), (source_id, c) in zip(second, direct, strict=True):
                        earlier_id, a = first[middle_id]
                        if earlier_id != source_id or any(
                                engine.automorphisms[b][engine.automorphisms[a][x]] != engine.automorphisms[c][x]
                                for x in source_rows[source_id]):
                            raise ValueError("expanded three-stage precomposition failed")
                    order = by_pair[i, k]["image"]["order"]
                    if by_pair[i, j]["image"]["order"] % order or by_pair[j, k]["image"]["order"] % order:
                        raise ValueError("expanded interval image-order divisibility failed")
                    triples += 1
        ranks = sorted({h["generators"] for h in homs})
        target_certificates[name] = {"probe": probe_certificate(name), "engine": engine.certificate(),
                                     "partitions": {str(d): engine.partition(d).certificate() for d in ranks}}
        profiles[name] = {"cpu_seconds": time.process_time()-probe_cpu,
                          "wall_seconds": time.monotonic()-probe_wall,
                          "target_setup_cpu_seconds": target_setup_cpu,
                          "stage_homomorphism_count": sum(h["full_homomorphism_count"] for h in homs),
                          "stage_hom_orbit_count": sum(len(h["representatives"]) for h in homs),
                          "maximum_evaluation_degree": max_degree,
                          "maximum_assignment_count": max(h["candidate_assignment_count"] for h in homs),
                          "compact_generator_maximum": max(ranks), "block_pairs": len(pairs),
                          "triple_compositions": triples,
                          "word_evaluation_visits": MAX_WORD_VISITS-budget.remaining,
                          "exact_order_cache_hits": engine.cache_hits-cache_before}
    result = {"schema_version": 4, "invariant": "persistent-Q-rank-expanded",
              "rank_convention": "cardinality-of-image-after-stagewise-R_Q", "method": method,
              "probes": list(TARGETS), "basepoint": document["basepoint"],
              "distance_scale": document["distance_scale"], "scales": document["scales"],
              "input_sha256": input_sha, "source_sha256": source_sha,
              "diagram": diagram, "pairs": pairs, "certificates": certificates,
              "homomorphisms": homomorphisms, "target_certificates": target_certificates}
    result["full_stream"] = stream_digests(result)
    if common.digest(document) != input_sha or common.source_manifest()["sha256"] != source_sha:
        raise ValueError("expanded input or source changed during computation")
    result["runtime"] = common.runtime_record(start, {})
    result["runtime_details"] = {"shared_setup": shared, "per_probe": profiles}
    return _native(result)


def main(argv=None):
    common = _common()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input")
    parser.add_argument("output")
    parser.add_argument("--method", choices=common.METHODS, default="spanning-tree")
    args = parser.parse_args(argv)
    if Path(args.input).resolve() == Path(args.output).resolve():
        raise ValueError("expanded output must not replace its input")
    limits, start = common.bound_resources(), time.monotonic()
    result = compute_qrank(common.read_json(args.input), args.method)
    result["runtime"] = common.runtime_record(start, limits)
    common.write_json(args.output, result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
