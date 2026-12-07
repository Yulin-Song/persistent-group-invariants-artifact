"""Certified based pi1 diagrams for exact, all-scale noisy Rips filtrations.

Connected common-neighbor links certify isomorphisms during single-edge
insertions. We keep every observed scale, but construct presentations only at
conservative block boundaries. Equal-birth edges are processed in a recorded
auxiliary order; a whole observed batch is compressed only if every insertion
has the certificate. Presentations and maps always use the based component.

Canonical coordinates come from the original spanning-tree presentation and
tracked Tietze eliminations. Morse coordinates are built by the original
Morse implementation and independently replayed; their marking is never
silently replaced by canonical coordinates. See qrank/NOISE_GEOMETRY-v0.7.md.
"""

from collections import Counter, deque
from itertools import combinations, groupby
from pathlib import Path

from sympy import Matrix

from .corank import _smith, _tietze_trace
from .filtration import Filtration
from .marked_paths import _commutator_pair
from .morse_pi1 import MorsePi1, MorsePresentation, _build_stage, verify_certificate
from .noise_common import digest, file_hash, validate_metric
from .pi1 import Presentation, _Tree, free_reduce
from .presentations import substitute
from .q_orbits import verify_unit_certificate
from .q_rank import _compact_presentation

MAX_REWRITE_VISITS = 20_000_000
MAX_REPLAY_LETTERS = 20_000_000


def _native(value):
    if isinstance(value, dict):
        return {key: _native(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_native(item) for item in value]
    return value


def _inverse(word):
    return tuple(-letter for letter in reversed(word))


def _words(rows, generators):
    if not isinstance(rows, (list, tuple)):
        raise ValueError("presentation words must be an array")
    result = []
    letters = 0
    for row in rows:
        if not isinstance(row, (list, tuple)):
            raise ValueError("a presentation word must be an array")
        if any(type(x) is not int or x == 0 or abs(x) > generators for x in row):
            raise ValueError("word uses an invalid generator")
        letters += len(row)
        if letters > MAX_REPLAY_LETTERS:
            raise ValueError("diagram word boundary exceeded")
        result.append(tuple(row))
    return tuple(result)


def _expand(words, images):
    """Separate replay substitution, charged before each materialized image."""
    remaining = MAX_REWRITE_VISITS
    result = []
    for word in words:
        stack = []
        for letter in word:
            image = images[abs(letter) - 1]
            remaining -= len(image)
            if remaining < 0:
                raise ValueError("diagram replay substitution budget exceeded")
            for value in image if letter > 0 else _inverse(image):
                if stack and stack[-1] == -value:
                    stack.pop()
                else:
                    stack.append(value)
        result.append(tuple(stack))
    return tuple(result)


def _components(vertices, adjacency):
    unseen = set(vertices)
    result = []
    while unseen:
        seed = min(unseen)
        unseen.remove(seed)
        block = {seed}
        todo = [seed]
        while todo:
            for vertex in sorted(adjacency[todo.pop()] & unseen):
                unseen.remove(vertex)
                block.add(vertex)
                todo.append(vertex)
        result.append(sorted(block))
    return result


def _edge_blocks(document):
    matrix = document["distance_matrix"]
    n = len(matrix)
    adjacency = [set() for _ in range(n)]
    births = sorted((matrix[u][v], u, v) for u, v in combinations(range(n), 2))
    events = []
    boundaries = [0]
    for index, (scale, batch) in enumerate(groupby(births, key=lambda row: row[0]), 1):
        rows = []
        for _, u, v in batch:
            common = sorted(adjacency[u] & adjacency[v])
            link = _components(common, adjacency)
            if common:
                kind = "iso-connected-link" if len(link) == 1 else "quotient-disconnected-link"
            else:
                connected = any(u in part and v in part for part in _components(range(n), adjacency))
                kind = "free-generator" if connected else "component-merger"
            rows.append({"edge": [u, v], "kind": kind,
                         "common_neighbors": common, "link_components": link})
            adjacency[u].add(v)
            adjacency[v].add(u)
        iso = all(row["kind"] == "iso-connected-link" for row in rows)
        events.append({"index": index, "scale": scale, "all_pi1_isomorphisms": iso,
                       "auxiliary_edge_order": rows})
        if not iso:
            boundaries.append(index)
    return events, boundaries


def _births(document):
    matrix = document["distance_matrix"]
    vertices = range(len(matrix))
    result = [((v,), 0) for v in vertices]
    result.extend(((u, v), matrix[u][v]) for u, v in combinations(vertices, 2))
    result.extend((t, max(matrix[u][v] for u, v in combinations(t, 2)))
                  for t in combinations(vertices, 3))
    return tuple(sorted(result))


def _raw_record(raw):
    return {"tree_edges": _native(raw.tree_edges),
            "generator_edges": _native(raw.generator_edges),
            "relators": _native(raw.relators),
            "tree_parent": [[v, parent] for v, parent in sorted(raw._tree.parent.items())]}


def _raw_object(record, basepoint):
    parents = dict(record["tree_parent"])
    depth = {basepoint: 0}
    todo = set(parents) - {basepoint}
    while todo:
        ready = [v for v in todo if parents[v] in depth]
        if not ready:
            raise ValueError("invalid rooted presentation tree")
        for v in ready:
            depth[v] = depth[parents[v]] + 1
            todo.remove(v)
    tree_edges = tuple(map(tuple, record["tree_edges"]))
    generators = tuple(map(tuple, record["generator_edges"]))
    letters = dict.fromkeys(tree_edges, 0)
    letters.update((edge, i) for i, edge in enumerate(generators, 1))
    return Presentation(tree_edges, generators,
                        _words(record["relators"], len(generators)),
                        _Tree(parents, depth), letters)


def _compact(generators, relators):
    working, unit = _compact_presentation(generators, tuple(relators))
    trace = ({"type": "raw-unit-trivial", "steps": unit} if unit is not None
             else _tietze_trace(generators, tuple(relators), working))
    return {"generators": len(working.retained), "retained": list(working.retained),
            "relators": _native(working.relators),
            "original_images": _native(working.original_images), "trace": _native(trace)}


def _classification(compact):
    d = compact["generators"]
    relators = tuple(map(tuple, compact["relators"]))
    if not relators:
        return {"kind": "free", "rank": d}
    pairs = {_commutator_pair(word) for word in relators}
    if set(combinations(range(1, d + 1), 2)) <= pairs:
        smith = _smith(d, relators)
        return {"kind": "abelian", "rank": smith["free_rank"],
                "abelian_certificate": _native(smith)}
    return {"kind": "general", "rank": None}


def _method_record(method, raw, simplices, canonical):
    if method == "spanning-tree":
        return {"type": "raw-spanning-tree"}, canonical
    if canonical["trace"]["type"] == "raw-unit-trivial":
        # The raw proof certifies an empty presentation and zero marking. This
        # explicit route is allowed by the reviewed contract; it is not called
        # a Morse matching and has no fabricated matching certificate.
        record = {"type": "raw-unit-trivial-shortcut", "generator_edges": [], "relators": [],
                  "edge_projection": [[list(edge), []] for edge in sorted(raw._letters)],
                  "unit_certificate": canonical["trace"]["steps"]}
        return record, _compact(0, ())
    stage = _build_stage(simplices, next(v for v, parent in raw._tree.parent.items() if parent is None))
    record = {"type": "morse", "generator_edges": _native(stage.generator_edges),
              "relators": _native(stage.relators),
              "edge_projection": [[list(edge), list(word)] for edge, word in sorted(stage.edge_projection.items())],
              "certificate": _native(stage.certificate)}
    return record, _compact(len(stage.generator_edges), stage.relators)


def _method_object(block, basepoint):
    raw = _raw_object(block["raw"], basepoint)
    record = block["method_presentation"]
    if record["type"] == "raw-spanning-tree":
        return raw
    edges = tuple(map(tuple, record["generator_edges"]))
    entries = record["edge_projection"]
    projection = {tuple(edge): word for (edge, _), word in
                  zip(entries, _words([row[1] for row in entries], len(edges)), strict=True)}
    if len(projection) != len(entries) or set(projection) != set(raw._letters):
        raise ValueError("method edge projection must cover each based edge exactly once")
    return MorsePresentation(raw.tree_edges, edges, _words(record["relators"], len(edges)),
                             raw._tree, raw._letters, projection, record.get("certificate", {}))


def _markings(raw, method, canonical, method_compact):
    raw_labels = {edge: i for i, edge in enumerate(raw.generator_edges)}
    to_canonical = tuple(tuple(canonical["original_images"][raw_labels[method.generator_edges[k - 1]]])
                         for k in method_compact["retained"])
    if isinstance(method, MorsePresentation):
        original = tuple(method.edge_projection[raw.generator_edges[k - 1]] for k in canonical["retained"])
    else:
        original = tuple((k,) for k in canonical["retained"])
    from_canonical = substitute(original, tuple(map(tuple, method_compact["original_images"])),
                                MAX_REWRITE_VISITS)
    return _native(to_canonical), _native(from_canonical)


def build_diagram(document, method="spanning-tree"):
    """Build conservative pi1-isomorphism blocks and explicit based markings."""
    validate_metric(document)
    if method not in ("spanning-tree", "morse"):
        raise ValueError("unknown pi1 method")
    events, boundaries = _edge_blocks(document)
    births = _births(document)
    scales = document["scales"]
    blocks = []
    locator = [None] * len(scales)
    for block_id, index in enumerate(boundaries):
        end = boundaries[block_id + 1] - 1 if block_id + 1 < len(boundaries) else len(scales) - 1
        simplices = tuple(s for s, birth in births if birth <= scales[index])
        raw = Presentation._build(simplices, document["basepoint"])
        compact = _compact(len(raw.generator_edges), raw.relators)
        method_record, method_compact = _method_record(method, raw, simplices, compact)
        block = {"block_id": block_id, "index": index, "end_index": end, "scale": scales[index],
                 "raw": _raw_record(raw), "compact": compact,
                 "method_presentation": method_record, "method_compact": method_compact,
                 **_classification(compact)}
        own_class = _classification(method_compact)
        block["method_kind"] = own_class["kind"]
        block["method_rank"] = own_class["rank"]
        if "abelian_certificate" in own_class:
            block["method_abelian_certificate"] = own_class["abelian_certificate"]
        own = _method_object(block, document["basepoint"])
        block["to_canonical"], block["from_canonical"] = _markings(raw, own, compact, method_compact)
        block["marking_proof"] = "raw-unit-shortcut" if method_record["type"] == "raw-unit-trivial-shortcut" else "replayed-elementary-transformations"
        blocks.append(block)
        locator[index:end + 1] = [block_id] * (end - index + 1)
    root = Path(__file__).parent
    sources = {name: file_hash(root / name) for name in
               ("noise_diagram.py", "pi1.py", "presentations.py", "q_rank.py", "q_orbits.py",
                "morse_pi1.py", "corank.py", "marked_paths.py")}
    return {"schema_version": 3, "invariant": "persistent-fundamental-group-noise",
            "method": method, "basepoint": document["basepoint"],
            "distance_scale": document["distance_scale"], "scales": list(scales),
            "input_sha256": digest(document), "source_bindings": sources,
            "locator": locator, "blocks": blocks, "edge_events": events}


def image_words(diagram, source_block, target_block, coordinates="method"):
    """Actual images of compact source generators, including both tree paths."""
    blocks = diagram["blocks"]
    if (type(source_block) is not int or type(target_block) is not int
            or not 0 <= source_block <= target_block < len(blocks)):
        raise ValueError("block pair must satisfy 0 <= source <= target < block count")
    if coordinates not in ("method", "canonical"):
        raise ValueError("unknown diagram coordinates")
    source, target = blocks[source_block], blocks[target_block]
    key = "compact" if coordinates == "canonical" else "method_compact"
    sc, tc = source[key], target[key]
    if not sc["generators"]:
        return ()
    if not tc["generators"]:
        return ((),) * sc["generators"]
    basepoint = diagram["basepoint"]
    if coordinates == "canonical":
        raw_source, raw_target = _raw_object(source["raw"], basepoint), _raw_object(target["raw"], basepoint)
    else:
        raw_source, raw_target = _method_object(source, basepoint), _method_object(target, basepoint)
    words = raw_source._images_in(raw_target)
    selected = tuple(words[k - 1] for k in sc["retained"])
    return substitute(selected, tuple(map(tuple, tc["original_images"])), MAX_REWRITE_VISITS)


def _independent_raw(document, index):
    """Reconstruct the deterministic tree presentation directly from distances."""
    matrix, threshold = document["distance_matrix"], document["scales"][index]
    n, base = len(matrix), document["basepoint"]
    edges = [(u, v) for u in range(n) for v in range(u + 1, n) if matrix[u][v] <= threshold]
    adjacency = {v: [] for v in range(n)}
    for u, v in edges:
        adjacency[u].append(v); adjacency[v].append(u)
    parents = {base: None}
    queue = deque([base])
    while queue:
        u = queue.popleft()
        for v in sorted(adjacency[u]):
            if v not in parents:
                parents[v] = u; queue.append(v)
    tree = sorted(tuple(sorted((v, p))) for v, p in parents.items() if p is not None)
    generators = [edge for edge in edges if edge[0] in parents and edge not in set(tree)]
    alphabet = dict.fromkeys(tree, 0)
    alphabet.update((edge, i) for i, edge in enumerate(generators, 1))
    relators = []
    for a, b, c in combinations(range(n), 3):
        if a in parents and max(matrix[a][b], matrix[a][c], matrix[b][c]) <= threshold:
            word = free_reduce((alphabet[a, b], alphabet[b, c], -alphabet[a, c]))
            if word:
                relators.append(list(word))
    return {"tree_edges": _native(tree), "generator_edges": _native(generators),
            "relators": relators, "tree_parent": [[v, parents[v]] for v in sorted(parents)]}


def _replay_compact(generators, relators, compact):
    if type(compact.get("generators")) is not int or compact["generators"] < 0:
        raise ValueError("invalid compact generator count")
    d = compact["generators"]
    retained = compact.get("retained")
    if (not isinstance(retained, list) or len(retained) != d
            or any(type(g) is not int or not 1 <= g <= generators for g in retained)
            or retained != sorted(set(retained))):
        raise ValueError("invalid retained original labels")
    final_relators = _words(compact["relators"], d)
    final_images = _words(compact["original_images"], d)
    if len(final_images) != generators:
        raise ValueError("compact substitution coverage is incomplete")
    trace = compact["trace"]
    if trace.get("type") == "raw-unit-trivial":
        if set(trace) != {"type", "steps"}:
            raise ValueError("invalid raw-unit trace fields")
        verify_unit_certificate(generators, relators, trace["steps"])
        if d or final_relators or any(final_images):
            raise ValueError("unit proof must export the trivial presentation and marking")
        return
    if (trace.get("type") != "unit-letter-eliminations"
            or set(trace) != {"type", "steps", "inverse_images", "round_trip_proof"}
            or trace["round_trip_proof"] != "each-elimination-relator-and-retained-identity"):
        raise ValueError("unknown compact proof")
    current = tuple(relators)
    images = tuple((g,) for g in range(1, generators + 1))
    survivors = set(range(1, generators + 1))
    for step in trace["steps"]:
        index, generator = step["relator_index"], step["generator"]
        if (type(index) is not int or not 0 <= index < len(current)
                or type(generator) is not int or generator not in survivors):
            raise ValueError("invalid Tietze elimination step")
        relation = current[index]
        if digest(list(relation)) != digest(step["relator"]):
            raise ValueError("Tietze elimination relator changed")
        positions = [i for i, letter in enumerate(relation) if abs(letter) == generator]
        if len(positions) != 1:
            raise ValueError("Tietze pivot does not occur exactly once")
        position = positions[0]
        left, right = relation[:position], relation[position + 1:]
        replacement = free_reduce(_inverse(left) + _inverse(right) if relation[position] > 0 else right + left)
        if digest(list(replacement)) != digest(step["replacement"]) or any(abs(x) == generator for x in replacement):
            raise ValueError("Tietze inverse substitution is invalid")
        substitution = tuple(replacement if g == generator else (g,) for g in range(1, generators + 1))
        if _expand((relation,), substitution) != ((),):
            raise ValueError("Tietze pivot relation does not become the identity")
        current = tuple(w for w in _expand(current[:index] + current[index + 1:], substitution) if w)
        images = _expand(images, substitution)
        survivors.remove(generator)
        if sum(map(len, current)) + sum(map(len, images)) > MAX_REPLAY_LETTERS:
            raise ValueError("Tietze replay intermediate letter boundary exceeded")
    if retained != sorted(survivors):
        raise ValueError("Tietze retained labels do not match the trace")
    reindex = {g: (i,) for i, g in enumerate(retained, 1)}
    final = tuple(reindex.get(g, ()) for g in range(1, generators + 1))
    if _expand(current, final) != final_relators or _expand(images, final) != final_images:
        raise ValueError("compact words disagree with independent elimination replay")
    if any(final_images[g - 1] != (i,) for i, g in enumerate(retained, 1)):
        raise ValueError("retained generator inverse failed")
    if trace.get("inverse_images") != [[g] for g in retained]:
        raise ValueError("Tietze inverse marking changed")


def _check_abelian(compact, certificate):
    d = compact["generators"]
    relators = compact["relators"]
    required = set(combinations(range(1, d + 1), 2))
    if not required <= {_commutator_pair(tuple(w)) for w in relators}:
        raise ValueError("abelian classification lacks commutation relations")
    columns, locator, where = [], [], {}
    for word in relators:
        vector = [0] * d
        for x in word:
            vector[abs(x) - 1] += 1 if x > 0 else -1
        if not any(vector):
            locator.append(None); continue
        key = tuple(vector)
        if key not in where:
            where[key] = len(columns); columns.append(vector)
        locator.append(where[key])
    if columns != _native(certificate["relation_columns"]) or locator != certificate["original_relator_column_indices"]:
        raise ValueError("abelian relation lattice does not cover every relator")
    relation = Matrix(d, len(columns), lambda i, j: columns[j][i])
    for key in ("diagonal", "left", "right"):
        rows = certificate[key]
        if (not isinstance(rows, list) or any(not isinstance(row, list) for row in rows)
                or any(type(value) is not int for row in rows for value in row)):
            raise ValueError("Smith transforms require integer matrix entries")
    if (any(type(value) is not int or value < 0 for value in certificate["orders"])
            or type(certificate["free_rank"]) is not int):
        raise ValueError("Smith invariants require nonnegative integer orders")
    diagonal = Matrix(certificate["diagonal"]) if columns else Matrix.zeros(d, 0)
    left = Matrix(certificate["left"])
    right = Matrix(certificate["right"]) if columns else Matrix.zeros(0, 0)
    if (left.shape != (d, d) or right.shape != (len(columns), len(columns))
            or left * relation * right != diagonal
            or abs(left.det()) != 1 or abs(right.det()) != 1):
        raise ValueError("abelian Smith transforms are not unimodular inverses")
    if any(diagonal[i, j] for i in range(diagonal.rows) for j in range(diagonal.cols) if i != j):
        raise ValueError("abelian Smith matrix is not diagonal")
    orders = [abs(int(diagonal[i, i])) if i < diagonal.cols else 0 for i in range(d)]
    nonzero = [value for value in orders if value]
    if (orders[:len(nonzero)] != nonzero or any(b % a for a, b in zip(nonzero, nonzero[1:]))
            or orders != certificate["orders"] or certificate["free_rank"] != orders.count(0)
            or certificate["torsion_orders"] != [value for value in orders if value > 1]):
        raise ValueError("abelian Smith invariants changed")


def _check_classification(block, own=False):
    compact = block["method_compact" if own else "compact"]
    prefix = "method_" if own else ""
    kind, rank = block[prefix + "kind"], block[prefix + "rank"]
    if kind not in ("free", "abelian", "general") or (rank is not None and type(rank) is not int):
        raise ValueError("invalid group classification or rank type")
    relators, d = compact["relators"], compact["generators"]
    if not relators:
        if kind != "free" or rank != d:
            raise ValueError("free classification disagrees with the presentation")
        return
    commutative = set(combinations(range(1, d + 1), 2)) <= {_commutator_pair(tuple(w)) for w in relators}
    if commutative:
        certificate = block[prefix + "abelian_certificate"]
        _check_abelian(compact, certificate)
        if kind != "abelian" or rank != certificate["free_rank"]:
            raise ValueError("abelian classification changed")
    elif kind != "general" or rank is not None:
        raise ValueError("unsupported presentation was misclassified")


def _normal_form(word, block, own=False):
    prefix = "method_" if own else ""
    kind = block[prefix + "kind"]
    if kind == "free":
        return free_reduce(word)
    if kind == "general":
        return None
    compact = block["method_compact" if own else "compact"]
    vector = [0] * compact["generators"]
    for x in word:
        vector[abs(x) - 1] += 1 if x > 0 else -1
    certificate = block[prefix + "abelian_certificate"]
    values = [sum(a * b for a, b in zip(row, vector)) for row in certificate["left"]]
    return tuple(value % order if order else value for value, order in zip(values, certificate["orders"]))


def _independent_map(source, target, basepoint, source_coordinates="canonical", target_coordinates="canonical"):
    """Re-read only the retained source loops; do not call _images_in."""
    parents = dict(source["raw"]["tree_parent"])
    def path(v):
        vertices = []
        while v is not None:
            vertices.append(v); v = parents[v]
        return vertices[::-1]
    sc = source["compact" if source_coordinates == "canonical" else "method_compact"]
    tc = target["compact" if target_coordinates == "canonical" else "method_compact"]
    source_record = source["method_presentation"]
    edges = source["raw"]["generator_edges"] if source_coordinates == "canonical" or source_record["type"] == "raw-spanning-tree" else source_record["generator_edges"]
    target_record = target["method_presentation"]
    if target_coordinates == "canonical" or target_record["type"] == "raw-spanning-tree":
        labels = {tuple(edge): () for edge in target["raw"]["tree_edges"]}
        labels.update((tuple(edge), (g,)) for g, edge in enumerate(target["raw"]["generator_edges"], 1))
    else:
        labels = {tuple(edge): tuple(word) for edge, word in target_record["edge_projection"]}
    results = []
    for retained in sc["retained"]:
        u, v = edges[retained - 1]
        loop = path(u) + path(v)[::-1]
        word = []
        for a, b in zip(loop, loop[1:]):
            image = labels[tuple(sorted((a, b))) ]
            word.extend(image if a < b else _inverse(image))
        results.extend(_expand((word,), tuple(map(tuple, tc["original_images"]))))
    return tuple(results)


def _verify_events(document, events):
    """Independent union/find replay of links, components, batches and locator."""
    matrix = document["distance_matrix"]
    n = len(matrix)
    adjacency = [set() for _ in range(n)]
    global_parent = list(range(n))
    def find(parent, x):
        while parent[x] != x:
            x = parent[x]
        return x
    def union(parent, a, b):
        a, b = find(parent, a), find(parent, b)
        parent[max(a, b)] = min(a, b)
    batches = [list(batch) for _, batch in groupby(sorted((matrix[u][v], u, v) for u, v in combinations(range(n), 2)), key=lambda x: x[0])]
    if len(events) != len(batches):
        raise ValueError("edge-event stage coverage is incomplete")
    boundaries = [0]
    for index, (batch, event) in enumerate(zip(batches, events), 1):
        if (type(event["index"]) is not int or type(event["scale"]) is not int
                or event["index"] != index or event["scale"] != document["scales"][index]):
            raise ValueError("edge-event index or scale changed")
        rows = event["auxiliary_edge_order"]
        if len(rows) != len(batch):
            raise ValueError("equal-birth batch coverage changed")
        all_iso = True
        for (_, u, v), row in zip(batch, rows):
            if digest(row["edge"]) != digest([u, v]):
                raise ValueError("auxiliary edge ordering changed")
            common = sorted(adjacency[u].intersection(adjacency[v]))
            parent = {x: x for x in common}
            for a in common:
                for b in common:
                    if b in adjacency[a]:
                        union(parent, a, b)
            parts = {}
            for a in common:
                parts.setdefault(find(parent, a), []).append(a)
            components = sorted(parts.values(), key=lambda part: min(part))
            if common:
                kind = "iso-connected-link" if len(components) == 1 else "quotient-disconnected-link"
            else:
                kind = "free-generator" if find(global_parent, u) == find(global_parent, v) else "component-merger"
            if (row["kind"] != kind or digest(row["common_neighbors"]) != digest(common)
                    or digest(row["link_components"]) != digest(components)):
                raise ValueError("edge link/component certificate is invalid")
            all_iso = all_iso and kind == "iso-connected-link"
            adjacency[u].add(v); adjacency[v].add(u); union(global_parent, u, v)
        if event["all_pi1_isomorphisms"] is not all_iso:
            raise ValueError("equal-birth batch was incorrectly compressed")
        if not all_iso:
            boundaries.append(index)
    return boundaries


def verify_diagram(document, diagram):
    """Reconstruct metric topology and replay every marking and actual map.

    The checker never invokes build_diagram or the Morse matching constructor.
    For a general presentation its elementary transformation proofs certify the
    marking; no unavailable general word-problem oracle is claimed.
    """
    validate_metric(document)
    if (type(diagram.get("schema_version")) is not int or diagram.get("schema_version") != 3
            or diagram.get("invariant") != "persistent-fundamental-group-noise"
            or diagram.get("method") not in ("spanning-tree", "morse")
            or diagram.get("input_sha256") != digest(document)
            or type(diagram.get("basepoint")) is not int or diagram.get("basepoint") != document["basepoint"]
            or type(diagram.get("distance_scale")) is not int or diagram.get("distance_scale") != document["distance_scale"]
            or digest(diagram.get("scales")) != digest(document["scales"])):
        raise ValueError("diagram input identity or schema changed")
    root = Path(__file__).parent
    expected_sources = {name: file_hash(root / name) for name in
                        ("noise_diagram.py", "pi1.py", "presentations.py", "q_rank.py", "q_orbits.py",
                         "morse_pi1.py", "corank.py", "marked_paths.py")}
    if diagram.get("source_bindings") != expected_sources:
        raise ValueError("diagram compactor or mathematical source binding changed")
    boundaries = _verify_events(document, diagram["edge_events"])
    blocks = diagram["blocks"]
    if len(blocks) != len(boundaries):
        raise ValueError("diagram block coverage is incomplete")
    locator = [None] * len(document["scales"])
    births = _births(document)
    morses = shortcuts = general_checks = 0
    for block_id, (index, block) in enumerate(zip(boundaries, blocks)):
        end = boundaries[block_id + 1] - 1 if block_id + 1 < len(boundaries) else len(locator) - 1
        if (any(type(block.get(key)) is not int for key in ("block_id", "index", "end_index", "scale"))
                or block.get("block_id") != block_id or block.get("index") != index
                or block.get("end_index") != end or block.get("scale") != document["scales"][index]):
            raise ValueError("block locator interval changed")
        locator[index:end + 1] = [block_id] * (end - index + 1)
        raw_record = _independent_raw(document, index)
        if digest(block["raw"]) != digest(raw_record):
            raise ValueError("raw based presentation disagrees with metric reconstruction")
        raw = _raw_object(raw_record, document["basepoint"])
        _replay_compact(len(raw.generator_edges), raw.relators, block["compact"])
        _check_classification(block)
        record = block["method_presentation"]
        own = _method_object(block, document["basepoint"])
        expected_marking_proof = ("raw-unit-shortcut" if record["type"] == "raw-unit-trivial-shortcut"
                                  else "replayed-elementary-transformations")
        if block.get("marking_proof") != expected_marking_proof:
            raise ValueError("marking proof route changed")
        if diagram["method"] == "spanning-tree":
            if record != {"type": "raw-spanning-tree"} or block["method_compact"] != block["compact"]:
                raise ValueError("spanning-tree method coordinates changed")
        elif record["type"] == "raw-unit-trivial-shortcut":
            verify_unit_certificate(len(raw.generator_edges), raw.relators, record["unit_certificate"])
            if (record["generator_edges"] or record["relators"]
                    or set(own.edge_projection) != set(raw._letters)
                    or any(own.edge_projection.values())):
                raise ValueError("raw-unit shortcut marking is not trivial")
            shortcuts += 1
        elif record["type"] == "morse":
            simplices = tuple((s, birth) for s, birth in births if birth <= block["scale"])
            filtration = Filtration(document["basepoint"], (block["scale"],), simplices, 2)
            morse_document = MorsePi1(filtration, (own,)).to_document()
            verify_certificate(filtration, morse_document)
            morses += 1
        else:
            raise ValueError("Morse block lacks an actual Morse certificate or labelled unit proof")
        _replay_compact(len(own.generator_edges), own.relators, block["method_compact"])
        _check_classification(block, True)
        to_canonical = _words(block["to_canonical"], block["compact"]["generators"])
        from_canonical = _words(block["from_canonical"], block["method_compact"]["generators"])
        if (to_canonical != _independent_map(block, block, document["basepoint"], "method", "canonical")
                or from_canonical != _independent_map(block, block, document["basepoint"], "canonical", "method")):
            raise ValueError("explicit method/canonical marking disagrees with actual retained loops")
        if len(to_canonical) != block["method_compact"]["generators"] or len(from_canonical) != block["compact"]["generators"]:
            raise ValueError("marking generator coverage is incomplete")
        for own_target, first, second in [(False, from_canonical, to_canonical),
                                           (True, to_canonical, from_canonical)]:
            composed = _expand(first, second)
            for g, word in enumerate(composed, 1):
                actual, identity = _normal_form(word, block, own_target), _normal_form((g,), block, own_target)
                if actual is not None and actual != identity:
                    raise ValueError("bidirectional marking round trip failed")
                if actual is None:
                    general_checks += 1
        for relators, marking, own_target in [(block["method_compact"]["relators"], to_canonical, False),
                                               (block["compact"]["relators"], from_canonical, True)]:
            for word in _expand(relators, marking):
                normal = _normal_form(word, block, own_target)
                if normal is not None and normal != _normal_form((), block, own_target):
                    raise ValueError("marking does not preserve a defining relation")
    if digest(diagram["locator"]) != digest(locator):
        raise ValueError("full original-scale locator changed")
    pair_count = 0
    for i, source in enumerate(blocks):
        for j in range(i, len(blocks)):
            target = blocks[j]
            canonical = image_words(diagram, i, j, "canonical")
            own = image_words(diagram, i, j, "method")
            if (canonical != _independent_map(source, target, document["basepoint"])
                    or own != _independent_map(source, target, document["basepoint"], "method", "method")):
                raise ValueError("actual based inclusion map reconstruction failed")
            transported = _expand(own, tuple(map(tuple, target["to_canonical"])))
            canonical_transport = _expand(source["to_canonical"], canonical)
            for left, right in zip(transported, canonical_transport):
                a, b = _normal_form(left, target), _normal_form(right, target)
                if a is not None and a != b:
                    raise ValueError("actual method map disagrees with checked canonical transport")
                if a is None:
                    general_checks += 1
            pair_count += 1
    return {"status": "VERIFIED", "input_sha256": digest(document), "diagram_sha256": digest(diagram),
            "blocks": len(blocks), "original_stages": len(locator), "block_pairs": pair_count,
            "actual_morse_blocks": morses, "raw_unit_shortcuts": shortcuts,
            "general_equalities_proved_by_elementary_transport": general_checks,
            "checks": ["integer-metric", "independent-edge-link-and-batch-replay", "all-scale-locator",
                       "independent-raw-tree-reconstruction", "Tietze-inverse-replay", "actual-Morse-replay",
                       "bidirectional-markings", "all-actual-based-maps", "method-transport-equality"]}
