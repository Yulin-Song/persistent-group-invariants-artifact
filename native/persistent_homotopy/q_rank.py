"""Exact finite-probe quotients and persistent image cardinalities.

For a fixed finite group Q, simultaneous evaluation by every G -> Q has
kernel N_Q(G), so its image is a concrete copy of R_Q(G). Evaluating the
actual inclusion words at a target stage gives the image after applying
R_Q. See qrank/README.md for the constructions, proofs and provenance.
"""

import argparse
from dataclasses import dataclass
from itertools import product
import json
import os
from pathlib import Path
import resource
import sys
import tempfile
import time

from sympy.combinatorics import Permutation, PermutationGroup

from .filtration import Filtration, read_document
from .morse_pi1 import build_pi1, verify_certificate
from .presentations import simplify, SimplifiedPresentation
from .q_orbits import (NAMES, named_data, OrbitEngine, unit_trivial_certificate,
                       verify_unit_certificate)

MAX_TARGET_ORDER = 64
MAX_ASSIGNMENTS = 250_000
MAX_TOTAL_ASSIGNMENTS = 200_000
MAX_STAGES = 72
MAX_WORD_LETTERS = 10_000_000
MAX_WORD_VISITS = 250_000_000
MAX_PERMUTATION_DEGREE = 50_000
MAX_OUTPUT_BYTES = 128 * 1024 * 1024


@dataclass(frozen=True)
class TargetGroup:
    """A validated finite group with identity label zero and right products."""

    name: str
    table: tuple[tuple[int, ...], ...]
    inverses: tuple[int, ...]

    @property
    def order(self) -> int:
        return len(self.table)

    @classmethod
    def from_table(cls, name, table):
        if not isinstance(name, str) or not name.strip() or len(name) > 200:
            raise ValueError("target name must be a nonempty string of at most 200 characters")
        if not isinstance(table, (tuple, list)) or not 1 <= len(table) <= MAX_TARGET_ORDER:
            raise ValueError(f"target table requires between 1 and {MAX_TARGET_ORDER} rows")
        order = len(table)
        if any(not isinstance(row, (tuple, list)) or len(row) != order for row in table):
            raise ValueError("target multiplication table must be square")
        if any(type(value) is not int or not 0 <= value < order for row in table for value in row):
            raise ValueError("target entries must be integer element labels")
        table = tuple(tuple(row) for row in table)
        if table[0] != tuple(range(order)) or any(table[a][0] != a for a in range(order)):
            raise ValueError("target identity must have label zero")
        inverses = []
        for a in range(order):
            candidates = [b for b in range(order) if table[a][b] == table[b][a] == 0]
            if len(candidates) != 1:
                raise ValueError("each target element must have a unique two-sided inverse")
            inverses.append(candidates[0])
        if any(table[table[a][b]][c] != table[a][table[b][c]]
               for a in range(order) for b in range(order) for c in range(order)):
            raise ValueError("target multiplication must be associative")
        return cls(name, table, tuple(inverses))


def target_group(name: str) -> TargetGroup:
    """Build a named target or read a JSON object with name and table fields."""
    if name in NAMES:
        return TargetGroup.from_table(name, named_data(name)[0])
    document = read_document(Path(name))
    if not isinstance(document, dict) or set(document) != {"name", "table"}:
        raise ValueError("target JSON must contain exactly name and table")
    return TargetGroup.from_table(document["name"], document["table"])


def _validated_words(words, generators):
    words = tuple(tuple(word) for word in words)
    if sum(map(len, words)) > MAX_WORD_LETTERS:
        raise ValueError("exported words exceed the 10000000-letter boundary")
    if any(type(letter) is not int or not 1 <= abs(letter) <= generators
           for word in words for letter in word):
        raise ValueError("word contains an invalid signed generator letter")
    return words


@dataclass
class _WordBudget:
    remaining: int = MAX_WORD_VISITS

    def evaluate(self, word, images, target):
        if len(word) > self.remaining:
            raise ValueError("finite-probe word-evaluation budget exceeded")
        self.remaining -= len(word)
        value = 0
        for letter in word:
            image = images[abs(letter) - 1]
            value = target.table[value][image if letter > 0 else target.inverses[image]]
        return value


def evaluate_word(word, images, target: TargetGroup) -> int:
    """Evaluate a signed word in Q, with the empty word representing identity."""
    images = tuple(images)
    if any(type(image) is not int or not 0 <= image < target.order for image in images):
        raise ValueError("generator images must be target element labels")
    word = _validated_words((word,), len(images))[0]
    return _WordBudget().evaluate(word, images, target)


def homomorphisms(generators: int, relators, target: TargetGroup) -> dict:
    """Enumerate every homomorphism, returning assignments in the original basis.

    Single-occurrence Tietze eliminations preserve all assignments bijectively.
    The retained-generator search is bounded, and every lifted assignment is
    checked against every original relator before becoming an output record.
    ``retained`` lists original labels in compact-generator order. The explicit
    generator_labels records give compact k -> original retained[k-1]. Both
    simplified relators and original_images use the compact alphabet.
    """
    if type(generators) is not int or not 0 <= generators <= 10_000:
        raise ValueError("presentation generator count must be between 0 and 10000")
    relators = _validated_words(relators, generators)
    working, triviality = _compact_presentation(generators, relators)
    if target.order ** len(working.retained) > MAX_ASSIGNMENTS:
        raise ValueError("finite-probe assignment search exceeds 250000 states")
    if sum(map(len, working.relators)) + sum(map(len, working.original_images)) > MAX_WORD_LETTERS:
        raise ValueError("simplified presentation exceeds the exported letter boundary")
    budget = _WordBudget()
    assignments = []
    for images in product(range(target.order), repeat=len(working.retained)):
        if all(budget.evaluate(word, images, target) == 0 for word in working.relators):
            lifted = tuple(budget.evaluate(word, images, target) for word in working.original_images)
            if any(budget.evaluate(word, lifted, target) != 0 for word in relators):
                raise ValueError("Tietze assignment lift failed an original relator")
            assignments.append(lifted)
    if len(set(assignments)) != len(assignments):
        raise ValueError("Tietze assignment lift is not injective")
    return {
        "assignments": sorted(assignments),
        "retained": working.retained,
        "generator_labels": [{"compact": compact, "original": original}
                             for compact, original in enumerate(working.retained, 1)],
        "relators": working.relators,
        "original_images": working.original_images,
        "search_assignments": target.order ** len(working.retained),
        "word_visits": MAX_WORD_VISITS - budget.remaining,
    }


def evaluation_subgroup(vectors, target: TargetGroup) -> dict:
    """Return an exact subgroup order with its full evaluation generators.

    Q^h acts faithfully on h disjoint Q-blocks by right multiplication.
    Identical coordinate columns can be merged and identity columns omitted,
    because their values on every generated word remain identical or trivial.
    SymPy's deterministic stabilizer-chain method computes the subgroup order.
    """
    vectors = tuple(tuple(vector) for vector in vectors)
    width = len(vectors[0]) if vectors else 0
    if width > MAX_ASSIGNMENTS or any(len(vector) != width for vector in vectors):
        raise ValueError("evaluation vectors require equal widths at most 250000")
    if any(type(value) is not int or not 0 <= value < target.order
           for vector in vectors for value in vector):
        raise ValueError("evaluation vector contains an invalid target label")
    retained = []
    columns = set()
    for coordinate in range(width):
        column = tuple(vector[coordinate] for vector in vectors)
        if any(column) and column not in columns:
            columns.add(column)
            retained.append(coordinate)
    degree = target.order * len(retained)
    if degree > MAX_PERMUTATION_DEGREE:
        raise ValueError("finite-probe permutation degree exceeds 50000")
    generators = []
    seen = set()
    for vector in vectors:
        reduced = tuple(vector[coordinate] for coordinate in retained)
        if any(reduced) and reduced not in seen:
            seen.add(reduced)
            images = [block * target.order + target.table[value][element]
                      for block, element in enumerate(reduced) for value in range(target.order)]
            generators.append(Permutation(images))
    order = int(PermutationGroup(generators).order()) if generators else 1
    return {
        "order": order,
        "generators": vectors,
        "retained_coordinates": retained,
        "permutation_degree": degree,
        "algorithm": "faithful-right-regular-blocks-deterministic-schreier-sims",
    }


def _compact_presentation(generators, relators):
    """Use an independently replayed unit proof before general Tietze rewrites."""
    proof = unit_trivial_certificate(generators, relators)
    if proof is not None:
        verify_unit_certificate(generators, relators, proof)
        return SimplifiedPresentation((), (), ((),)*generators, 20_000_000), proof
    return simplify(generators, relators, max_visits=20_000_000,
                    max_letters=MAX_WORD_LETTERS), None


def orbit_homomorphisms(generators, relators, target, engine, budget=None):
    """Complete Hom coverage in explicit compact automorphism-orbit coordinates.

    Representatives are never labelled expanded assignments. The common full
    Cartesian partition and accepted/rejected orbit witnesses reconstruct every
    original homomorphism, using the recorded Tietze substitutions and autos.
    """
    if type(generators) is not int or not 0 <= generators <= 10_000:
        raise ValueError("presentation generator count must be between 0 and 10000")
    relators = _validated_words(relators, generators)
    working, triviality = _compact_presentation(generators, relators)
    partition = engine.partition(len(working.retained))
    budget = budget if budget is not None else _WordBudget()
    accepted, rejected = [], []
    for i, images in enumerate(partition.representatives):
        failed = next((k for k, word in enumerate(working.relators)
                       if budget.evaluate(word, images, target) != 0), None)
        if failed is not None:
            rejected.append((i, failed))
            continue
        # For a trivial stage the independent raw unit proof already certifies
        # that the one all-identity assignment satisfies all original relators.
        if triviality is None:
            lifted = tuple(budget.evaluate(word, images, target) for word in working.original_images)
            if any(budget.evaluate(word, lifted, target) != 0 for word in relators):
                raise ValueError("orbit Tietze lift fails an original relator")
        accepted.append(i)
    return {"retained": working.retained,
            "generator_labels": [{"compact": i, "original": g}
                                 for i, g in enumerate(working.retained, 1)],
            "simplified_relators": working.relators, "original_images": working.original_images,
            "unit_triviality_certificate": triviality,
            "homomorphism_orbits": {
                "coordinate_alphabet": "compact-retained-generators",
                "partition_generators": len(working.retained),
                "accepted_global_orbit_ids": accepted,
                "compact_representatives": tuple(partition.representatives[i] for i in accepted),
                "orbit_sizes": tuple(partition.sizes[i] for i in accepted),
                "stabilizer_automorphisms": tuple(partition.stabilizers[i] for i in accepted),
                "rejected_orbits_and_relator_witnesses": rejected,
                "raw_candidate_count": partition.states,
                "full_homomorphism_count": sum(partition.sizes[i] for i in accepted)}}


def persistent_q_rank(filtration: Filtration, target: TargetGroup, method="morse") -> dict:
    """Compute the entire based residual-quotient diagram in lossless schema2."""
    count = len(filtration.scales)
    if count > MAX_STAGES:
        raise ValueError("finite-probe calculation requires at most 72 stages")
    diagram = build_pi1(filtration, method)
    presentation = diagram.to_document()
    if method == "morse":
        verify_certificate(filtration, presentation)
    engine = OrbitEngine(target, assignment_limit=MAX_ASSIGNMENTS,
                         degree_limit=MAX_PERMUTATION_DEGREE)
    budget = _WordBudget()
    stages, lifted_representatives, local_ids = [], [], []
    total_orbits = exported_letters = full_homs = 0
    for original in presentation["stages"]:
        record = orbit_homomorphisms(len(original["generator_edges"]), original["relators"],
                                    target, engine, budget)
        homs = record["homomorphism_orbits"]
        total_orbits += len(homs["compact_representatives"])
        full_homs += homs["full_homomorphism_count"]
        if total_orbits > MAX_TOTAL_ASSIGNMENTS:
            raise ValueError("finite-probe diagram exceeds 200000 accepted orbit representatives")
        exported_letters += sum(map(len, original["relators"])) + sum(map(len, record["simplified_relators"])) + sum(map(len, record["original_images"]))
        if exported_letters > MAX_WORD_LETTERS:
            raise ValueError("finite-probe diagram exceeds the aggregate exported word boundary")
        stages.append({**original, **record, "homomorphism_count": homs["full_homomorphism_count"]})
        lifted_representatives.append(tuple(tuple(budget.evaluate(word, row, target)
                                                  for word in record["original_images"])
                                             for row in homs["compact_representatives"]))
        local_ids.append({global_id: i for i, global_id in enumerate(homs["accepted_global_orbit_ids"])})
    ranks = [[None]*count for _ in range(count)]
    pairs, by_pair = [], {}
    for source in range(count):
        S = stages[source]
        partition = engine.partition(len(S["retained"]))
        source_rows = S["homomorphism_orbits"]["compact_representatives"]
        for destination in range(source, count):
            words = diagram.image_words(source, destination)
            exported_letters += sum(map(len, words))
            if exported_letters > MAX_WORD_LETTERS:
                raise ValueError("finite-probe maps exceed the aggregate exported word boundary")
            compact_words = tuple(words[g-1] for g in S["retained"])
            transporters = []
            for assignment in lifted_representatives[destination]:
                restricted = tuple(budget.evaluate(word, assignment, target) for word in compact_words)
                global_id, auto_id = partition.locate(restricted, target.order)
                if global_id not in local_ids[source]:
                    raise ValueError("inclusion restriction is not a source homomorphism")
                local_id = local_ids[source][global_id]
                if tuple(engine.automorphisms[auto_id][x] for x in source_rows[local_id]) != restricted:
                    raise ValueError("orbit transporter does not reconstruct restriction")
                transporters.append({"source_orbit": local_id, "automorphism": auto_id})
            selected = sorted({r["source_orbit"] for r in transporters})
            image = engine.evaluation_image(tuple(source_rows[i] for i in selected))
            ranks[source][destination] = image["order"]
            pair = {"source": source, "target": destination, "image_words": words,
                    "compact_source_image_words": compact_words,
                    "orbit_precomposition": transporters, "selected_source_orbits": selected,
                    "image": image}
            pairs.append(pair)
            by_pair[source, destination] = pair
            if source == destination:
                if transporters != [{"source_orbit": i, "automorphism": 0}
                                     for i in range(len(source_rows))]:
                    raise ValueError("diagonal orbit map differs from identity")
                S["residual_group"] = image
    for first in range(count):
        rows = stages[first]["homomorphism_orbits"]["compact_representatives"]
        for middle in range(first, count):
            left = by_pair[first, middle]["orbit_precomposition"]
            for last in range(middle, count):
                right = by_pair[middle, last]["orbit_precomposition"]
                direct = by_pair[first, last]["orbit_precomposition"]
                for via, result in zip(right, direct, strict=True):
                    earlier = left[via["source_orbit"]]
                    if earlier["source_orbit"] != result["source_orbit"]:
                        raise ValueError("composed restriction reaches a different source orbit")
                    row = rows[result["source_orbit"]]
                    a, b, c = (engine.automorphisms[earlier["automorphism"]],
                               engine.automorphisms[via["automorphism"]],
                               engine.automorphisms[result["automorphism"]])
                    if any(b[a[x]] != c[x] for x in row):
                        raise ValueError("quotient maps disagree on an attainable source generator")
                if ranks[first][middle] % ranks[first][last] or ranks[middle][last] % ranks[first][last]:
                    raise ValueError("finite-probe image-order divisibility check failed")
    return {"schema_version": 2, "invariant": "persistent-q-rank",
            "rank_convention": "cardinality-of-image-after-stagewise-R_Q",
            "pi1_method": method, "basepoint": filtration.basepoint, "scales": filtration.scales,
            "target": {"name": target.name, "table": target.table,
                       "inverses": target.inverses, "order": target.order},
            "target_certificate": engine.certificate(),
            "homomorphism_partitions": {str(d): p.certificate() for d, p in sorted(engine._partitions.items())},
            "stages": stages, "pairs": pairs, "rank_matrix": ranks,
            "adjacent_maps": presentation["maps"],
            "validation": {"morse_certificate_verified": method == "morse",
                           "morse_verification_scheme": "structural-plus-unit-trivial-or-full-tietze" if method == "morse" else None,
                           "morse_verification_modes": {mode: sum(stage.get("morse_certificate", {}).get("verification") == mode
                                                                   for stage in presentation["stages"])
                                                        for mode in sorted({stage.get("morse_certificate", {}).get("verification", "full-tietze-replay")
                                                                            for stage in presentation["stages"]})} if method == "morse" else {},
                           "all_precompositions_checked": True, "all_triple_compositions_checked": True,
                           "image_order_divisibility_checked": True,
                           "total_orbit_representatives": total_orbits,
                           "full_homomorphism_count": full_homs,
                           "exported_word_letters": exported_letters,
                           "evaluation_word_visits": MAX_WORD_VISITS-budget.remaining,
                           "exact_order_cache_hits": engine.cache_hits}}


def _write_output(path: Path, document: dict) -> None:
    payload = (json.dumps(document, sort_keys=True, separators=(",", ":")) + "\n").encode()
    if len(payload) > MAX_OUTPUT_BYTES:
        raise ValueError("finite-probe output exceeds 128MiB")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".q-rank-", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        temporary = None
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _bound_resources():
    """Bound each CLI process, leaving memory for its PBS parent and libraries.

    Linux runs inside the 4GiB PBS request. A 3GiB address-space bound makes a
    large algebra allocation fail in the child. macOS uses a different virtual
    address layout, so its CLI retains the CPU bound without an AS restriction.
    """
    existing_soft, existing_hard = resource.getrlimit(resource.RLIMIT_CPU)
    hard = 310 if existing_hard == resource.RLIM_INFINITY else min(310, existing_hard)
    soft = min(300, hard)
    if existing_soft != resource.RLIM_INFINITY:
        soft = min(soft, existing_soft)
    resource.setrlimit(resource.RLIMIT_CPU, (soft, hard))
    memory = None
    if sys.platform.startswith("linux"):
        memory_soft, memory_hard = resource.getrlimit(resource.RLIMIT_AS)
        memory = 3 * 1024**3
        hard_memory = memory if memory_hard == resource.RLIM_INFINITY else min(memory, memory_hard)
        memory = hard_memory if memory_soft == resource.RLIM_INFINITY else min(hard_memory, memory_soft)
        resource.setrlimit(resource.RLIMIT_AS, (memory, hard_memory))
    return {"cpu_soft_limit_seconds": soft, "cpu_hard_limit_seconds": hard,
            "address_space_limit_bytes": memory}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--target", required=True, help="C2, C3, S3, A5, Q8, D8 or a target-table JSON file")
    parser.add_argument("--method", choices=("morse", "spanning-tree"), default="morse")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output.resolve() == args.input.resolve():
            raise ValueError("output must differ from the filtration input")
        if args.target not in NAMES and args.output.resolve() == Path(args.target).resolve():
            raise ValueError("output must differ from the target table input")
        limits = _bound_resources()
        start = time.monotonic()
        target = target_group(args.target)
        filtration = Filtration.read(args.input, rips_dimension=2,
                                     max_stages=MAX_STAGES, max_points=64, max_vertices=64,
                                     max_simplices=100_000, clique_trial_limit=10_000_000)
        document = persistent_q_rank(filtration, target, args.method)
        usage = resource.getrusage(resource.RUSAGE_SELF)
        document["runtime"] = {"wall_seconds": time.monotonic() - start,
                               "cpu_seconds": usage.ru_utime + usage.ru_stime,
                               "user_cpu_seconds": usage.ru_utime,
                               "system_cpu_seconds": usage.ru_stime,
                               "peak_rss_bytes": int(usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)),
                               **limits}
        _write_output(args.output, document)
        print(json.dumps({"output": str(args.output), "target": target.name,
                          "stages": len(filtration.scales)}))
        return 0
    except MemoryError:
        print("q-rank: address-space memory limit exceeded", file=sys.stderr)
        return 2
    except (ValueError, OSError, TypeError) as exc:
        print(f"q-rank: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
