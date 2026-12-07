"""Exact coranks on certified free/abelian pi1 diagrams and their images.

The invariant is maximal free-quotient rank. Unsupported presentations stay
explicit: this module does not implement general Makanin--Razborov elimination.
See corank/MATHEMATICS.md for the proofs and the fixed experimental scope.
"""

import argparse
from collections import Counter, deque
from dataclasses import dataclass
from functools import reduce
from itertools import combinations
import json
from math import gcd
from pathlib import Path
import resource
import sys
import time

from sympy import Matrix, ZZ
from sympy.matrices.normalforms import smith_normal_decomp

from .filtration import Filtration
from .marked_paths import _commutator_pair
from .morse_pi1 import build_pi1, verify_certificate
from .pi1 import free_reduce
from .q_orbits import verify_unit_certificate
from .q_rank import (
    _bound_resources,
    _compact_presentation,
    _validated_words,
    _write_output,
)

MAX_LETTERS = 10_000_000
MAX_GRAPH_LETTERS = 250_000
MAX_BASIS_LETTERS = 1_000_000
MAX_COMPACT_GENERATORS = 12
MAX_SMITH_COLUMNS = 256


@dataclass
class Budget:
    remaining: int = 250_000_000

    def spend(self, cost):
        if cost > self.remaining:
            raise ValueError("corank word-work limit exceeded")
        self.remaining -= cost


def inverse(word):
    return tuple(-x for x in reversed(word))


def rewrite(words, images, budget):
    """Substitute signed words, charging expansion before materializing it."""
    result = []
    for word in words:
        budget.spend(sum(len(images[abs(x) - 1]) for x in word))
        result.append(
            free_reduce(
                y
                for x in word
                for y in (images[x - 1] if x > 0 else inverse(images[-x - 1]))
            )
        )
    return tuple(result)


def _tietze_trace(generators, relators, working):
    """Independently replay elementary eliminations, proving both inverses.

    The shared simplifier supplies the candidate. This replay reconstructs
    every step from raw relators; no assumption that a surjection is an
    isomorphism is made. Each compact inverse is a retained ORIGINAL letter.
    """
    current = tuple(relators)
    images = tuple((i,) for i in range(1, generators + 1))
    retained = set(range(1, generators + 1))
    budget = Budget(20_000_000)
    trace = []
    while True:
        chosen = None
        for index, word in enumerate(current):
            counts = Counter(map(abs, word))
            for position, letter in enumerate(word):
                if counts[abs(letter)] == 1:
                    chosen = index, position, letter
                    break
            if chosen is not None:
                break
        if chosen is None:
            break
        index, position, letter = chosen
        word = current[index]
        # u*x*v=1 gives x=u^-1*v^-1. u*x^-1*v=1 gives x=v*u.
        replacement = free_reduce(
            inverse(word[:position]) + inverse(word[position + 1 :])
            if letter > 0
            else word[position + 1 :] + word[:position]
        )
        generator = abs(letter)
        trace.append(
            {
                "relator_index": index,
                "relator": word,
                "generator": generator,
                "replacement": replacement,
            }
        )
        substitutions = tuple(
            replacement if i == generator else (i,) for i in range(1, generators + 1)
        )
        current = tuple(
            w
            for w in rewrite(
                current[:index] + current[index + 1 :], substitutions, budget
            )
            if w
        )
        images = rewrite(images, substitutions, budget)
        if sum(map(len, current)) + sum(map(len, images)) > MAX_LETTERS:
            raise ValueError("Tietze replay intermediate letter limit exceeded")
        retained.remove(generator)
    retained = tuple(sorted(retained))
    compact = {g: (i,) for i, g in enumerate(retained, 1)}
    substitutions = tuple(compact.get(i, ()) for i in range(1, generators + 1))
    final_relators = rewrite(current, substitutions, budget)
    final_images = rewrite(images, substitutions, budget)
    if (
        retained != working.retained
        or final_relators != working.relators
        or final_images != working.original_images
    ):
        raise ValueError("shared simplifier disagrees with independent Tietze replay")
    if any(final_images[g - 1] != (i,) for i, g in enumerate(retained, 1)):
        raise ValueError("retained-original generator identity failed")
    return {
        "type": "unit-letter-eliminations",
        "steps": trace,
        "inverse_images": tuple((g,) for g in retained),
        "round_trip_proof": "each-elimination-relator-and-retained-identity",
    }


def exponents(word, count):
    result = [0] * count
    for letter in word:
        result[abs(letter) - 1] += 1 if letter > 0 else -1
    return tuple(result)


def _smith(generators, relators):
    """Columns generate the relation lattice; P*R*Q=D sends v to P*v."""
    # Zero columns and duplicate columns do not change the integer lattice.
    # Keep their locator so every original relator can still be checked. Bound
    # the distinct columns BEFORE SymPy constructs its square right transform.
    columns = []
    locators = []
    indices = {}
    for word in relators:
        vector = exponents(word, generators)
        if not any(vector):
            locators.append(None)
            continue
        if vector not in indices:
            if len(columns) >= MAX_SMITH_COLUMNS:
                raise ValueError(
                    "Smith relation lattice exceeds 256 distinct nonzero columns"
                )
            indices[vector] = len(columns)
            columns.append(vector)
        locators.append(indices[vector])
    relations = Matrix(generators, len(columns), lambda i, j: columns[j][i])
    diagonal, left, right = smith_normal_decomp(relations, domain=ZZ)
    if (
        left * relations * right != diagonal
        or abs(left.det()) != 1
        or abs(right.det()) != 1
        or any(
            diagonal[i, j]
            for i in range(diagonal.rows)
            for j in range(diagonal.cols)
            if i != j
        )
    ):
        raise ValueError("invalid exact Smith decomposition")
    orders = [
        abs(int(diagonal[i, i])) if i < diagonal.cols else 0 for i in range(generators)
    ]
    nonzero = [x for x in orders if x]
    if orders[: len(nonzero)] != nonzero or any(
        b % a for a, b in zip(nonzero, nonzero[1:])
    ):
        raise ValueError("Smith entries violate divisibility or zero ordering")
    native = lambda matrix: [[int(x) for x in row] for row in matrix.tolist()]
    return {
        "relation_columns": columns,
        "original_relator_column_indices": locators,
        "relation_column_compression": "drop-zero-and-duplicate-columns-with-locators",
        "diagonal": native(diagonal),
        "left": native(left),
        "right": native(right),
        "orders": orders,
        "free_rank": orders.count(0),
        "torsion_orders": [x for x in orders if x > 1],
        "coordinate_convention": "column-v-maps-to-left-times-v",
    }


def presentation_corank(generators, relators):
    """Return exact certificates where supported and honest bounds otherwise."""
    if type(generators) is not int or not 0 <= generators <= 10_000:
        raise ValueError("generator count must be an integer between 0 and 10000")
    relators = tuple(free_reduce(w) for w in _validated_words(relators, generators))
    relators = tuple(w for w in relators if w)
    working, unit = _compact_presentation(generators, relators)
    d = len(working.retained)
    if d > MAX_COMPACT_GENERATORS:
        raise ValueError("corank exceeds 12 retained generators")
    if unit is not None:
        # Replay the raw proof at this API boundary as well as in the shared
        # simplifier: each step has one remaining occurrence, then all vanish.
        verify_unit_certificate(generators, relators, unit)
    proof = (
        {"type": "verified-unit-triviality", "certificate": unit}
        if unit is not None
        else _tietze_trace(generators, relators, working)
    )
    common = {
        "retained": working.retained,
        "simplified_relators": working.relators,
        "original_images": working.original_images,
        "tietze_certificate": proof,
    }
    if not working.relators:
        return {
            **common,
            "kind": "free",
            "corank": d,
            "corank_bounds": [d, d],
            "free_rank": d,
            "corank_proof": "Tietze-isomorphism-to-F_d-and-abelianization-upper-bound",
        }
    pairs = {_commutator_pair(w) for w in working.relators}
    smith = _smith(d, working.relators)
    if not set(combinations(range(1, d + 1), 2)) <= pairs:
        b = smith["free_rank"]
        return {
            **common,
            "kind": "unsupported",
            "corank": b if b <= 1 else None,
            "corank_bounds": [min(1, b), b],
            "abelianization_certificate": smith,
            "reason": "no-certified-free-or-abelian-target-normal-form",
        }
    # An abelian group's free quotient is cyclic. A nonzero free Smith
    # coordinate gives an onto-Z map; finite abelian groups give only F_0.
    value = int(smith["free_rank"] > 0)
    return {
        **common,
        "kind": "abelian",
        "corank": value,
        "corank_bounds": [value, value],
        "free_rank": smith["free_rank"],
        "commutator_pairs": sorted(p for p in pairs if p is not None),
        "abelian_certificate": smith,
        "corank_proof": "abelian-free-quotients-are-cyclic;free-Smith-coordinate-witness",
    }


def coordinates(word, stage):
    smith = stage["abelian_certificate"]
    vector = exponents(word, len(stage["retained"]))
    values = [
        sum(int(a) * b for a, b in zip(row, vector, strict=True))
        for row in smith["left"]
    ]
    return tuple(
        v % order if order else v
        for v, order in zip(values, smith["orders"], strict=True)
    )


def normal_form(word, stage):
    return free_reduce(word) if stage["kind"] == "free" else coordinates(word, stage)


def folded_subgroup(words, *, budget=None):
    """Incrementally fold a bouquet of paths, retaining a based free basis.

    Union/find merges vertex constraints. Signed inverse traversals represent
    ONE unoriented edge, so a positive-label edge is counted exactly once.
    A separate slow global-quotient oracle is used by the mathematical tests.
    """
    words = tuple(tuple(w) for w in words)
    if any(type(a) is not int or a == 0 for w in words for a in w):
        raise ValueError("subgroup words require nonzero signed integer letters")
    words = tuple(free_reduce(w) for w in words)
    letters = sum(map(len, words))
    if letters > MAX_GRAPH_LETTERS:
        raise ValueError("Stallings graph exceeds 250000 input letters")
    budget = budget if budget is not None else Budget()
    parent = [0]
    outgoing = [{}]
    pending = deque()

    def new_vertex():
        v = len(parent)
        parent.append(v)
        outgoing.append({})
        return v

    def find(v):
        while parent[v] != v:
            parent[v] = parent[parent[v]]
            v = parent[v]
        return v

    def edge(u, label, v):
        if label in outgoing[u]:
            pending.append((outgoing[u][label], v))
        else:
            outgoing[u][label] = v

    for word in words:
        current = 0
        for i, label in enumerate(word):
            target = 0 if i == len(word) - 1 else new_vertex()
            edge(current, label, target)
            edge(target, -label, current)
            current = target
    while pending:
        u, v = map(find, pending.popleft())
        if u == v:
            continue
        # Keeping vertex zero whenever it is involved preserves the base.
        u, v = sorted((u, v))
        parent[v] = u
        budget.spend(len(outgoing[v]))
        for label, target in outgoing[v].items():
            if label in outgoing[u]:
                pending.append((outgoing[u][label], target))
            else:
                outgoing[u][label] = target
        outgoing[v] = {}
    graph = {
        u: {a: find(v) for a, v in edges.items()}
        for u, edges in enumerate(outgoing)
        if find(u) == u
    }
    for u, edges in graph.items():
        for a, v in edges.items():
            if graph[v].get(-a) != u:
                raise ValueError("folded graph fails inverse-traversal consistency")
    leaves = deque(v for v, edges in graph.items() if v != 0 and len(edges) <= 1)
    while leaves:
        v = leaves.popleft()
        if v not in graph or v == 0 or len(graph[v]) > 1:
            continue
        if graph[v]:
            ((a, u),) = graph[v].items()
            del graph[u][-a]
            if u != 0 and len(graph[u]) <= 1:
                leaves.append(u)
        del graph[v]
    # Deterministic BFS labels make union/find representative choices irrelevant.
    labels = {0: 0}
    queue = deque([0])
    tree = set()
    previous = {0: None}
    while queue:
        u = queue.popleft()
        for a, v in sorted(graph[u].items()):
            if v not in labels:
                labels[v] = len(labels)
                previous[v] = u, a
                tree.add((u, a, v) if a > 0 else (v, -a, u))
                queue.append(v)
    if len(labels) != len(graph):
        raise ValueError("folded graph is disconnected")
    edges = sorted(
        (u, a, v) for u, arcs in graph.items() for a, v in arcs.items() if a > 0
    )

    def root_path(v):
        result = []
        while previous[v] is not None:
            v, a = previous[v]
            result.append(a)
        budget.spend(len(result))
        return tuple(reversed(result))

    basis = []
    for u, a, v in edges:
        if (u, a, v) not in tree:
            word = free_reduce(root_path(u) + (a,) + inverse(root_path(v)))
            if sum(map(len, basis)) + len(word) > MAX_BASIS_LETTERS:
                raise ValueError("Stallings basis letter limit exceeded")
            basis.append(word)
    # Contracting the BFS tree leaves E-(V-1) independent loops. The folded
    # immersion embeds that graph's pi1 into the ambient free group, so these
    # loops form a free basis of the actual image subgroup, not an upper bound.
    rank = len(edges) - len(graph) + 1
    if rank != len(basis):
        raise ValueError("folded graph cycle rank and free basis disagree")
    for word in (*words, *basis):
        v = 0
        for a in word:
            budget.spend(1)
            v = graph[v].get(a, -1)
            if v == -1:
                raise ValueError("subgroup generator fails graph membership")
        if v != 0:
            raise ValueError("subgroup generator is not a based graph loop")
    return {
        "kind": "free-subgroup",
        "corank": rank,
        "free_rank": rank,
        "graph": {
            "basepoint": 0,
            "vertices": len(graph),
            "edges": sorted((labels[u], a, labels[v]) for u, a, v in edges),
            "edge_convention": "positive-label-unoriented-edges",
        },
        "basis": basis,
        "input_letters": letters,
        "proof": "complete-fold-immersion-and-E-minus-V-plus-one",
    }


def image_corank(words, target, *, budget=None):
    """Compute the subgroup inside the certified target, not its abelian image."""
    words = _validated_words(words, len(target["retained"]))
    if target["kind"] == "free":
        return folded_subgroup(words, budget=budget)
    if target["kind"] != "abelian":
        raise ValueError("image target lacks a certified normal form")
    values = tuple(coordinates(w, target) for w in words)
    orders = target["abelian_certificate"]["orders"]
    free = [i for i, o in enumerate(orders) if o == 0]
    matrix = Matrix(len(free), len(values), lambda i, j: values[j][free[i]])
    rank = int(matrix.rank())
    witness = next((i for i in free if any(v[i] for v in values)), None)
    divisor = (
        reduce(gcd, (abs(v[witness]) for v in values), 0)
        if witness is not None
        else None
    )
    return {
        "kind": "abelian-subgroup",
        "corank": int(rank > 0),
        "free_rank": rank,
        "generator_Smith_coordinates": values,
        "ambient_Smith_orders": orders,
        "onto_Z_witness": (
            None
            if witness is None
            else {"coordinate": witness, "divide_by_gcd": divisor}
        ),
        "proof": "finite-kernel-projection-to-free-Smith-coordinates",
    }


def persistent_corank(filtration, method="morse"):
    """Recompute the unchanged pi1 diagram and all its exact image coranks."""
    if len(filtration.scales) > 72:
        raise ValueError("corank requires at most 72 observations")
    diagram = build_pi1(filtration, method)
    raw = diagram.to_document()
    if method == "morse":
        verify_certificate(filtration, raw)
    stages = []
    exported = 0
    for stage in raw["stages"]:
        certificate = presentation_corank(
            len(stage["generator_edges"]), stage["relators"]
        )
        if certificate["kind"] == "unsupported":
            raise ValueError(
                f"unsupported stage {len(stages)}: {certificate['corank_bounds']}"
            )
        exported += sum(map(len, stage["relators"])) + sum(
            map(len, certificate["simplified_relators"])
        )
        exported += sum(map(len, certificate["original_images"]))
        for step in certificate["tietze_certificate"].get("steps", []):
            exported += len(step["relator"]) + len(step["replacement"])
        if exported > MAX_LETTERS:
            raise ValueError("corank stage certificates exceed aggregate letter limit")
        stages.append({**stage, **certificate})
    count = len(stages)
    matrix = [[None] * count for _ in range(count)]
    pairs = []
    maps = {}
    budget = Budget()
    cache = {}
    basis_letters = 0
    max_tuple = 0
    for i, source in enumerate(stages):
        for j in range(i, count):
            target = stages[j]
            original = diagram.image_words(i, j)
            actual = rewrite(original, target["original_images"], budget)
            compact = tuple(actual[g - 1] for g in source["retained"])
            reconstructed = rewrite(source["original_images"], compact, budget)
            if any(
                normal_form(a, target) != normal_form(b, target)
                for a, b in zip(actual, reconstructed, strict=True)
            ):
                raise ValueError("source/target Tietze transport square fails")
            for word in rewrite(source["simplified_relators"], compact, budget):
                if any(normal_form(word, target)):
                    raise ValueError("inclusion fails a source compact relator")
            if i == j and any(
                normal_form(a, target) != normal_form(b, target)
                for a, b in zip(actual, source["original_images"], strict=True)
            ):
                raise ValueError("diagonal map is not the identity")
            key = (j, compact)
            if key not in cache:
                cache[key] = image_corank(compact, target, budget=budget)
            image = cache[key]
            basis_letters += sum(map(len, image.get("basis", [])))
            if basis_letters > MAX_BASIS_LETTERS:
                raise ValueError("diagram exceeds aggregate subgroup basis letters")
            exported += sum(map(len, original)) + sum(map(len, compact))
            exported += sum(map(len, image.get("basis", []))) + len(
                image.get("graph", {}).get("edges", [])
            )
            if exported > MAX_LETTERS:
                raise ValueError(
                    "corank diagram exceeds aggregate exported word boundary"
                )
            max_tuple = max(max_tuple, sum(map(len, compact)))
            maps[i, j] = compact
            matrix[i][j] = image["corank"]
            if i == j and matrix[i][j] != source["corank"]:
                raise ValueError("diagonal image differs from stage corank")
            pairs.append(
                {
                    "source": i,
                    "target": j,
                    "image_words": original,
                    "compact_source_image_words": compact,
                    "image": image,
                }
            )
    triples = 0
    for i in range(count):
        for j in range(i, count):
            for k in range(j, count):
                composed = rewrite(maps[i, j], maps[j, k], budget)
                if any(
                    normal_form(a, stages[k]) != normal_form(b, stages[k])
                    for a, b in zip(composed, maps[i, k], strict=True)
                ):
                    raise ValueError("direct and composed based maps disagree")
                if matrix[i][k] > matrix[i][j] or matrix[i][j] > stages[i]["corank"]:
                    raise ValueError("corank quotient monotonicity failed")
                triples += 1
    return {
        "schema_version": 1,
        "invariant": "persistent-corank",
        "rank_convention": "maximal-free-quotient-rank-of-original-pi1-image",
        "pi1_method": method,
        "basepoint": filtration.basepoint,
        "scales": filtration.scales,
        "stages": stages,
        "adjacent_maps": raw["maps"],
        "pairs": pairs,
        "rank_matrix": matrix,
        "validation": {
            "morse_certificate_verified": method == "morse",
            "all_pair_count": len(pairs),
            "composition_triples": triples,
            "exported_word_letters": exported,
            "basis_letters": basis_letters,
            "max_compact_image_tuple_letters": max_tuple,
            "word_visits": 250_000_000 - budget.remaining,
            "source_monotonicity_assumed": False,
            "four_point_inequality_assumed": False,
        },
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--method", choices=("morse", "spanning-tree"), default="morse")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.output.resolve() == args.input.resolve():
            raise ValueError("output must differ from input")
        limits = _bound_resources()
        start = time.monotonic()
        filtration = Filtration.read(
            args.input,
            rips_dimension=2,
            max_stages=72,
            max_points=64,
            max_vertices=64,
            max_simplices=100_000,
            clique_trial_limit=10_000_000,
        )
        result = persistent_corank(filtration, args.method)
        usage = resource.getrusage(resource.RUSAGE_SELF)
        result["runtime"] = {
            "wall_seconds": time.monotonic() - start,
            "cpu_seconds": usage.ru_utime + usage.ru_stime,
            "user_cpu_seconds": usage.ru_utime,
            "system_cpu_seconds": usage.ru_stime,
            "peak_rss_bytes": int(
                usage.ru_maxrss * (1 if sys.platform == "darwin" else 1024)
            ),
            **limits,
        }
        _write_output(args.output, result)
        print(
            json.dumps(
                {
                    "output": str(args.output),
                    "stages": len(filtration.scales),
                    "pairs": len(result["pairs"]),
                }
            )
        )
        return 0
    except (ValueError, OSError, TypeError, MemoryError) as error:
        print(f"corank: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
