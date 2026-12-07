"""Discrete-Morse presentations with replayable elementary group operations.

The rooted tree is shared with the edge-path implementation. Higher pairs
reduce its presentation using the published framework of Brendel et al. (2015),
Computing fundamental groups from point clouds, DOI 10.1007/s00200-014-0244-1.
Our deterministic matching is a choice within that framework, rather than a
reimplementation of their specific matching algorithm. Each stage is independent.
An acyclic
matching certifies the reductions. The separate replay below verifies explicit
Tietze operations, including the boundary identities of paired tetrahedra.
"""

from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from itertools import combinations, pairwise

from .filtration import Filtration, Simplex
from .pi1 import Edge, PersistentPi1, Presentation, Word, free_reduce
from .presentations import simplify, substitute

MAX_SEARCH_ARCS = 20_000_000
MAX_REWRITE_LETTERS = 20_000_000
MAX_WORD_LETTERS = 10_000


def _inverse(word: Word) -> Word:
    return tuple(-letter for letter in reversed(word))


def _facets(cell: Simplex) -> tuple[Simplex, ...]:
    return tuple(combinations(cell, len(cell) - 1)) if len(cell) > 1 else ()


def _order(dependencies: dict) -> list:
    """Order a node before its dependencies, which must remain available."""
    incoming = dict.fromkeys(dependencies, 0)
    for targets in dependencies.values():
        for target in targets:
            incoming[target] += 1
    ready = [node for node, degree in incoming.items() if degree == 0]
    heapify(ready)
    result = []
    while ready:
        node = heappop(ready)
        result.append(node)
        for target in sorted(dependencies[node]):
            incoming[target] -= 1
            if incoming[target] == 0:
                heappush(ready, target)
    if len(result) != len(dependencies):
        raise ValueError("Morse certificate has a cyclic dependency")
    return result


def _graph(cells: tuple[Simplex, ...], matching: tuple) -> dict:
    graph = {cell: set(_facets(cell)) for cell in cells}
    used = set()
    for face, coface in matching:
        if face not in graph or coface not in graph or face not in graph[coface]:
            raise ValueError("matching pair is not a simplex incidence")
        if face in used or coface in used:
            raise ValueError("a Morse cell occurs in multiple pairs")
        used.update((face, coface))
        graph[coface].remove(face)
        graph[face].add(coface)
    return graph


def _matching(cells: tuple[Simplex, ...], raw: Presentation) -> tuple:
    tree_pairs = tuple(((vertex,), tuple(sorted((vertex, parent))))
                       for vertex, parent in sorted(raw._tree.parent.items())
                       if parent is not None)
    graph = _graph(cells, tree_pairs)
    used = {cell for pair in tree_pairs for cell in pair}
    cofaces = {cell: [] for cell in cells}
    for cell in cells:
        for face in _facets(cell):
            cofaces[face].append(cell)
    pairs = list(tree_pairs)
    remaining = MAX_SEARCH_ARCS

    # A candidate reverses just coface -> face. Excluding that arc, a path
    # coface -> ... -> face would close a circuit after the reversal.
    # One accepted reversal therefore preserves acyclicity inductively.
    for width in (3, 2):
        for face in sorted(cell for cell in cells if len(cell) == width):
            if face in used:
                continue
            for coface in sorted(cofaces[face]):
                if coface in used:
                    continue
                seen = {coface}
                stack = [coface]
                while stack and face not in seen:
                    node = stack.pop()
                    for target in graph[node]:
                        remaining -= 1
                        if remaining < 0:
                            raise ValueError("Morse incidence-search budget exceeded")
                        if node == coface and target == face:
                            continue
                        if target not in seen:
                            seen.add(target)
                            stack.append(target)
                if face in seen:
                    continue
                graph[coface].remove(face)
                graph[face].add(coface)
                used.update((face, coface))
                pairs.append((face, coface))
                break
    return tuple(pairs)


def _triangle(raw: Presentation, cell: Simplex) -> Word:
    a, b, c = cell
    return raw.encode_edges((a, b, c, a))


def _instructions(raw: Presentation, matching: tuple) -> tuple[list, list]:
    triangles = {face: coface for face, coface in matching if len(face) == 3}
    triangle_dependencies = {
        face: {other for other in _facets(coface) if other != face and other in triangles}
        for face, coface in triangles.items()
    }
    edges = {face: coface for face, coface in matching if len(face) == 2}
    edge_by_letter = {raw._letters[edge]: edge for edge in edges}
    edge_dependencies = {
        edge: {edge_by_letter[abs(letter)] for letter in _triangle(raw, cell)
               if abs(letter) in edge_by_letter and edge_by_letter[abs(letter)] != edge}
        for edge, cell in edges.items()
    }
    return ([(cell, triangles[cell]) for cell in _order(triangle_dependencies)],
            [(cell, edges[cell]) for cell in _order(edge_dependencies)])


@dataclass
class _Words:
    remaining: int = MAX_REWRITE_LETTERS

    def rewrite(self, words, images) -> tuple[Word, ...]:
        words = tuple(words)
        cost = sum(len(images[abs(letter) - 1]) for word in words for letter in word)
        if cost > self.remaining:
            raise ValueError("Morse word-expansion budget exceeded")
        result = substitute(words, images, self.remaining)
        self.remaining -= cost
        return result


def _bounded_output(edges, relators, projection, budget):
    """Try the existing Tietze reducer before enforcing exported word bounds.

    Transient expansions are bounded by the million-letter work budget. A
    long intermediate relator can therefore simplify below the exported limit.
    Raw generator/relator limits of the downstream exact solvers are unchanged.
    """
    fallback = None
    if (len(edges) > 32 or len(relators) > 64
            or sum(map(len, relators)) > MAX_WORD_LETTERS
            or sum(map(len, projection.values())) > MAX_WORD_LETTERS):
        working = simplify(len(edges), relators, max_visits=MAX_REWRITE_LETTERS,
                           max_letters=MAX_REWRITE_LETTERS)
        ordered = tuple(sorted(projection))
        rewritten = budget.rewrite((projection[edge] for edge in ordered), working.original_images)
        projection = dict(zip(ordered, rewritten, strict=True))
        edges = tuple(edges[index - 1] for index in working.retained)
        relators = working.relators
        fallback = {"retained": working.retained, "original_images": working.original_images}
    if (sum(map(len, relators)) > MAX_WORD_LETTERS
            or sum(map(len, projection.values())) > MAX_WORD_LETTERS):
        raise ValueError("Morse output remains incomplete: exported words exceed the letter boundary")
    return edges, relators, projection, fallback


@dataclass(frozen=True)
class MorsePresentation(Presentation):
    edge_projection: dict[Edge, Word]
    certificate: dict

    def _images_in(self, target: Presentation) -> tuple[Word, ...]:
        images = []
        letters = 0
        for left, right in self.generator_edges:
            word = target.encode_edges(self._tree.path_to(left) + self._tree.path_to(right)[::-1])
            letters += len(word)
            if letters > MAX_WORD_LETTERS:
                raise ValueError("Morse inclusion map exceeds the letter boundary")
            images.append(word)
        return tuple(images)

    def encode_edges(self, path) -> Word:
        words = []
        letters = 0
        for left, right in pairwise(path):
            edge = tuple(sorted((left, right)))
            word = self.edge_projection[edge]
            words.append(word if left < right else _inverse(word))
            letters += len(word)
            if letters > MAX_WORD_LETTERS:
                raise ValueError("Morse path exceeds the letter boundary")
        return free_reduce(letter for word in words for letter in word)


def _unit_trivial_witness(generators, relators):
    """Linear monotone proof: each newly killed generator occurs once.

    Relator letters may repeat: a power such as x^2 never proves x=1.
    The witness records the original relator index and the killed generator.
    This proof shares the raw tree presentation with the other backend.
    """
    remaining = [Counter(map(abs, word)) for word in relators]
    affected = defaultdict(list)
    for index, counts in enumerate(remaining):
        for letter in counts:
            affected[letter].append(index)
    ready = deque(i for i, counts in enumerate(remaining) if len(counts) == 1)
    known = set()
    witness = []
    while ready:
        index = ready.popleft()
        counts = remaining[index]
        if len(counts) != 1:
            continue
        (letter, occurrences), = counts.items()
        if occurrences != 1 or letter in known:
            continue
        known.add(letter)
        witness.append((index, letter))
        for other in affected[letter]:
            del remaining[other][letter]
            if len(remaining[other]) == 1:
                ready.append(other)
    return tuple(witness) if len(known) == generators else None


def _projection_record(records):
    result = {}
    if not isinstance(records, (list, tuple)):
        raise ValueError("invalid edge projection record")
    for record in records:
        if not isinstance(record, (list, tuple)) or len(record) != 2:
            raise ValueError("invalid edge projection record")
        edge, word = record
        if (not isinstance(edge, (list, tuple)) or not isinstance(word, (list, tuple))
                or len(edge) != 2 or any(type(v) is not int for v in edge)
                or edge[0] >= edge[1] or any(type(v) is not int for v in word)):
            raise ValueError("invalid edge projection record")
        edge = tuple(edge)
        if edge in result:
            raise ValueError("duplicate edge projection record")
        result[edge] = tuple(word)
    return result


def _build_stage(simplices: tuple[Simplex, ...], basepoint: int) -> MorsePresentation:
    raw = Presentation._build(simplices, basepoint)
    cells = tuple(cell for cell in simplices
                  if len(cell) <= 4 and cell[0] in raw._tree.parent)
    matching = _matching(cells, raw)
    tetrahedron_steps, edge_steps = _instructions(raw, matching)
    used = {cell for pair in matching for cell in pair}
    critical = tuple(cell for cell in cells if cell not in used)
    edges = tuple(cell for cell in critical if len(cell) == 2)
    compact = {edge: index for index, edge in enumerate(edges, 1)}
    projection = {edge: () for edge in raw.tree_edges}
    projection.update({edge: (index,) for edge, index in compact.items()})
    budget = _Words()

    # The projection follows H independently of the Tietze replay verifier.
    # Reverse dependency order evaluates the replacement's other edges first.
    for edge, cell in reversed(edge_steps):
        relator = _triangle(raw, cell)
        letter = raw._letters[edge]
        position = next(i for i, value in enumerate(relator) if abs(value) == letter)
        replacement = _inverse(relator[:position]) + _inverse(relator[position + 1:])
        if relator[position] < 0:
            replacement = _inverse(replacement)
        required = {raw.generator_edges[abs(value) - 1] for value in replacement}
        if not required <= projection.keys():
            raise ValueError("edge projection is not in acyclic dependency order")
        images = tuple(projection.get(original, ()) for original in raw.generator_edges)
        projection[edge] = budget.rewrite((replacement,), images)[0]
    images = tuple(projection[edge] for edge in raw.generator_edges)
    boundaries = (_triangle(raw, cell) for cell in critical if len(cell) == 3)
    relators = tuple(word for word in budget.rewrite(boundaries, images) if word)

    edges, relators, projection, fallback = _bounded_output(edges, relators, projection, budget)
    counts = [sum(len(cell) == width for cell in cells) for width in range(1, 5)]
    critical_counts = [sum(len(cell) == width for cell in critical) for width in range(1, 5)]
    # This is an additional group certificate, not an unrecorded assertion
    # that a reduced generator count equals the raw generator count.
    unit_witness = (_unit_trivial_witness(len(raw.generator_edges), raw.relators)
                    if not edges and not relators and not any(projection.values()) else None)
    certificate = {
        "schema_version": 1, "algorithm": "cycle-checked-lexical-3-to-2-then-2-to-1",
        "matching": matching, "critical_cells": critical,
        "cell_counts": counts, "critical_counts": critical_counts,
        "tetrahedron_deletions": tetrahedron_steps, "edge_eliminations": edge_steps,
        "edge_projection": [(edge, projection[edge]) for edge in sorted(projection)],
        "fallback": fallback, "backend": "morse+tietze" if fallback else "morse",
        "unit_trivial_witness": unit_witness,
        "verification": "raw-unit-trivial" if unit_witness is not None else "full-tietze-replay",
    }
    return MorsePresentation(raw.tree_edges, edges, relators, raw._tree, raw._letters,
                             projection, certificate)


@dataclass(frozen=True)
class MorsePi1(PersistentPi1):
    @classmethod
    def build(cls, filtration: Filtration) -> "MorsePi1":
        return cls(filtration, tuple(_build_stage(filtration.simplices_at(i), filtration.basepoint)
                                     for i in range(len(filtration.scales))))

    def to_document(self) -> dict:
        document = super().to_document()
        document["pi1_method"] = "morse"
        for output, stage in zip(document["stages"], self.stages, strict=True):
            output["morse_certificate"] = stage.certificate
        return document


def build_pi1(filtration: Filtration, method: str = "spanning-tree") -> PersistentPi1:
    """Select a presentation algorithm while preserving the original default."""
    if method == "spanning-tree":
        return PersistentPi1.build(filtration)
    if method == "morse":
        return MorsePi1.build(filtration)
    raise ValueError("pi1 method must be spanning-tree or morse")


def verify_certificate(filtration: Filtration, document: dict) -> None:
    """Independently replay reductions from the original tree presentation.

    A tetrahedron gives r_abc r_acd r_abd^-1 A r_bcd^-1 A^-1 = 1,
    where A is edge ab in the tree alphabet. Each face occurs once, so a
    paired face relation follows from the other three. A single-occurrence
    generator relation then permits an invertible Tietze elimination.
    These elementary checks establish group isomorphism without a word oracle.
    """
    if document.get("basepoint") != filtration.basepoint:
        raise ValueError("certificate basepoint mismatch")
    if len(document["stages"]) != len(filtration.scales):
        raise ValueError("certificate stage count mismatch")
    verified = []
    for index, output in enumerate(document["stages"]):
        raw = Presentation._build(filtration.simplices_at(index), filtration.basepoint)
        if output["scale"] != filtration.scales[index]:
            raise ValueError("certificate scale mismatch")
        if raw.tree_edges != tuple(map(tuple, output["tree_edges"])):
            raise ValueError("certificate tree-edge output mismatch")
        cells = tuple(cell for cell in filtration.simplices_at(index)
                      if len(cell) <= 4 and cell[0] in raw._tree.parent)
        certificate = output["morse_certificate"]
        matching = tuple((tuple(face), tuple(coface)) for face, coface in certificate["matching"])
        graph = _graph(cells, matching)
        _order(graph)
        expected_tree = {((v,), tuple(sorted((v, p)))) for v, p in raw._tree.parent.items() if p is not None}
        if {pair for pair in matching if len(pair[0]) == 1} != expected_tree:
            raise ValueError("certificate changed the rooted tree matching")
        used = {cell for pair in matching for cell in pair}
        critical = tuple(cell for cell in cells if cell not in used)
        if tuple(map(tuple, certificate["critical_cells"])) != critical:
            raise ValueError("critical cell list does not match the matching")
        counts = [sum(len(cell) == width for cell in cells) for width in range(1, 5)]
        critical_counts = [sum(len(cell) == width for cell in critical) for width in range(1, 5)]
        if certificate["cell_counts"] != counts or certificate["critical_counts"] != critical_counts:
            raise ValueError("critical or simplex counts differ from the certificate")
        if sum((-1)**i * value for i, value in enumerate(counts)) != sum(
                (-1)**i * value for i, value in enumerate(critical_counts)):
            raise ValueError("matching failed the Euler characteristic check")
        expected_tetra, expected_edges = _instructions(raw, matching)
        supplied_tetra = [(tuple(a), tuple(b)) for a, b in certificate["tetrahedron_deletions"]]
        supplied_edges = [(tuple(a), tuple(b)) for a, b in certificate["edge_eliminations"]]
        if supplied_tetra != expected_tetra or supplied_edges != expected_edges:
            raise ValueError("certificate elimination instructions differ from the matching")
        supplied = _projection_record(certificate["edge_projection"])
        unit_witness = certificate.get("unit_trivial_witness")
        if unit_witness is not None:
            if (certificate.get("verification") != "raw-unit-trivial"
                    or output["generator_edges"] or output["relators"]
                    or any(supplied.values())):
                raise ValueError("unit-trivial certificate requires an empty exported presentation and projection")
            if (not isinstance(unit_witness, (list, tuple))
                    or any(not isinstance(step, (list, tuple)) or len(step) != 2
                           or any(type(v) is not int for v in step) for step in unit_witness)):
                raise ValueError("invalid unit-trivial witness record")
            expected_witness = _unit_trivial_witness(len(raw.generator_edges), raw.relators)
            if expected_witness is None or tuple(map(tuple, unit_witness)) != expected_witness:
                raise ValueError("unit-trivial witness does not prove the original group trivial")
            projection = {edge: () for edge in (*raw.tree_edges, *raw.generator_edges)}
            if projection != supplied:
                raise ValueError("unit-trivial edge projection differs from the based graph")
            fallback = certificate["fallback"]
            critical_edges = tuple(cell for cell in critical if len(cell) == 2)
            if fallback is None:
                if critical_edges:
                    raise ValueError("unit-trivial exported generators require their fallback record")
            elif (set(fallback) != {"retained", "original_images"} or fallback["retained"]
                  or len(fallback["original_images"]) != len(critical_edges)
                  or any(fallback["original_images"])):
                raise ValueError("unit-trivial fallback record is not the empty presentation")
            verified.append((raw, (), projection))
            continue
        if certificate.get("verification", "full-tietze-replay") != "full-tietze-replay":
            raise ValueError("missing unit-trivial witness")
        relations = {cell: _triangle(raw, cell) for cell in cells if len(cell) == 3}
        for face, tetrahedron in supplied_tetra:
            if any(other not in relations for other in _facets(tetrahedron)):
                raise ValueError("tetrahedron deletion uses an unavailable face")
            a, b, c, d = tetrahedron
            ab = raw.encode_edges((a, b))
            identity = (relations[a, b, c] + relations[a, c, d]
                        + _inverse(relations[a, b, d]) + ab
                        + _inverse(relations[b, c, d]) + _inverse(ab))
            if free_reduce(identity):
                raise ValueError("tetrahedron sphere identity failed")
            del relations[face]
        original_images = tuple((i,) for i in range(1, len(raw.generator_edges) + 1))
        retained = set(range(1, len(raw.generator_edges) + 1))
        budget = _Words()
        for edge, triangle in supplied_edges:
            letter = raw._letters[edge]
            relator = relations.pop(triangle)
            if Counter(map(abs, relator))[letter] != 1:
                raise ValueError("Tietze generator does not occur exactly once")
            position = next(i for i, value in enumerate(relator) if abs(value) == letter)
            replacement = _inverse(relator[:position]) + _inverse(relator[position + 1:])
            if relator[position] < 0:
                replacement = _inverse(replacement)
            images = tuple(replacement if i == letter else (i,)
                           for i in range(1, len(raw.generator_edges) + 1))
            keys = tuple(relations)
            rewritten = budget.rewrite((*relations.values(), *original_images), images)
            relations = dict(zip(keys, rewritten[:len(keys)], strict=True))
            original_images = rewritten[len(keys):]
            retained.remove(letter)
        ordered = tuple(sorted(retained))
        compact = {letter: i for i, letter in enumerate(ordered, 1)}
        images = tuple((compact[i],) if i in compact else ()
                       for i in range(1, len(raw.generator_edges) + 1))
        keys = tuple(sorted(relations))
        reduced = budget.rewrite((relations[key] for key in keys), images)
        relators = tuple(word for word in reduced if word)
        original_images = budget.rewrite(original_images, images)
        edges = tuple(raw.generator_edges[i - 1] for i in ordered)
        fallback = certificate["fallback"]
        if fallback is not None:
            working = simplify(len(edges), relators, max_visits=MAX_REWRITE_LETTERS,
                               max_letters=MAX_REWRITE_LETTERS)
            if list(working.retained) != list(fallback["retained"]):
                raise ValueError("fallback retained generators mismatch")
            if working.original_images != tuple(map(tuple, fallback["original_images"])):
                raise ValueError("fallback substitutions mismatch")
            original_images = budget.rewrite(original_images, working.original_images)
            edges = tuple(edges[i - 1] for i in working.retained)
            relators = working.relators
        projection = dict(zip(raw.generator_edges, original_images, strict=True))
        projection.update({edge: () for edge in raw.tree_edges})
        if projection != supplied:
            raise ValueError("edge projection disagrees with independent Tietze replay")
        if (sum(map(len, relators)) > MAX_WORD_LETTERS
                or sum(map(len, projection.values())) > MAX_WORD_LETTERS):
            raise ValueError("certificate exported words exceed the letter boundary")
        if edges != tuple(map(tuple, output["generator_edges"])) or relators != tuple(map(tuple, output["relators"])):
            raise ValueError("output presentation differs from the replayed presentation")
        verified.append((raw, edges, projection))
    if len(document["maps"]) != max(0, len(verified) - 1):
        raise ValueError("certificate map count mismatch")
    for index, mapping in enumerate(document["maps"]):
        raw, edges, _ = verified[index]
        target_projection = verified[index + 1][2]
        expected = []
        for left, right in edges:
            loop = raw._tree.path_to(left) + raw._tree.path_to(right)[::-1]
            letters = []
            for u, v in pairwise(loop):
                word = target_projection[tuple(sorted((u, v)))]
                letters.extend(word if u < v else _inverse(word))
                if len(letters) > MAX_REWRITE_LETTERS:
                    raise ValueError("certificate map expansion exceeds its work budget")
            expected.append(free_reduce(letters))
            if sum(map(len, expected)) > MAX_WORD_LETTERS:
                raise ValueError("certificate map exceeds the letter boundary")
        if (mapping["source"] != index or mapping["target"] != index + 1
                or tuple(map(tuple, mapping["images"])) != tuple(expected)):
            raise ValueError("inclusion map differs from the certified source loop projection")
