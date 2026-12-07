"""Capacitated circulation core; exact source definitions copied without math changes.

The original _Dinic docstring describes its integer use; this same algorithm
uses ordered additive capacities supplied by LogMass in this package.
"""
from collections import deque


def _length(bar):
    return bar["death"] - bar["birth"]


def _cost2(left, right):
    return 2 * max(abs(left["birth"] - right["birth"]), abs(left["death"] - right["death"]))


def _candidates(clean, noisy):
    values = {0}
    values.update(_length(bar) for bar in clean)
    values.update(_length(bar) for bar in noisy)
    values.update(_cost2(left, right) for left in clean for right in noisy)
    return sorted(values)


class _Edge:
    __slots__ = ("to", "reverse", "capacity")

    def __init__(self, target, reverse, capacity):
        self.to, self.reverse, self.capacity = target, reverse, capacity


class _Dinic:
    """Integer blocking flow with iterative paths, independent of capacity size."""
    def __init__(self, vertices):
        self.graph = [[] for _ in range(vertices)]
        self.augmentations = 0
        self.bfs_rounds = 0

    def add(self, source, target, capacity):
        index = len(self.graph[source])
        reverse = len(self.graph[target])
        self.graph[source].append(_Edge(target, reverse, capacity))
        self.graph[target].append(_Edge(source, index, 0))
        return source, index

    def _levels(self, source):
        levels = [-1] * len(self.graph)
        levels[source] = 0
        queue = deque([source])
        while queue:
            vertex = queue.popleft()
            for edge in self.graph[vertex]:
                if edge.capacity and levels[edge.to] < 0:
                    levels[edge.to] = levels[vertex] + 1
                    queue.append(edge.to)
        return levels

    def _push(self, source, sink, limit, levels, pointers):
        vertices, path, amounts = [source], [], [limit]
        while vertices:
            vertex = vertices[-1]
            if vertex == sink:
                amount = amounts[-1]
                for previous, index in path:
                    edge = self.graph[previous][index]
                    edge.capacity -= amount
                    self.graph[edge.to][edge.reverse].capacity += amount
                self.augmentations += 1
                return amount
            while pointers[vertex] < len(self.graph[vertex]):
                edge = self.graph[vertex][pointers[vertex]]
                if edge.capacity and levels[edge.to] == levels[vertex] + 1:
                    break
                pointers[vertex] += 1
            if pointers[vertex] == len(self.graph[vertex]):
                levels[vertex] = -1
                vertices.pop(); amounts.pop()
                if path:
                    parent, _ = path.pop()
                    pointers[parent] += 1
                continue
            index = pointers[vertex]
            edge = self.graph[vertex][index]
            path.append((vertex, index))
            vertices.append(edge.to)
            amounts.append(min(amounts[-1], edge.capacity))
        return 0

    def flow(self, source, sink, limit):
        value = 0
        while value < limit:
            levels = self._levels(source)
            if levels[sink] < 0:
                break
            self.bfs_rounds += 1
            pointers = [0] * len(self.graph)
            while value < limit:
                amount = self._push(source, sink, limit - value, levels, pointers)
                if not amount:
                    break
                value += amount
        return value

    def reachable(self, source):
        return {index for index, level in enumerate(self._levels(source)) if level >= 0}


def _network(clean, noisy, total, epsilon2):
    labels = ["S", *[f"C:{i}" for i in range(len(clean))],
              *[f"N:{j}" for j in range(len(noisy))], "T"]
    edges = []
    for i, bar in enumerate(clean):
        count = bar["multiplicity"]
        edges.append(("S", f"C:{i}", count if _length(bar) > epsilon2 else 0, count))
    for i, left in enumerate(clean):
        for j, right in enumerate(noisy):
            if _cost2(left, right) <= epsilon2:
                edges.append((f"C:{i}", f"N:{j}", 0, total))
    for j, bar in enumerate(noisy):
        count = bar["multiplicity"]
        edges.append((f"N:{j}", "T", count if _length(bar) > epsilon2 else 0, min(count, total)))
    edges.append(("T", "S", 0, total))
    return labels, edges


def _feasible(clean, noisy, total, epsilon2):
    for j, bar in enumerate(noisy):
        if _length(bar) > epsilon2 and bar["multiplicity"] > total:
            return False, {"kind": "mandatory_noise_exceeds_clean_total", "epsilon2": epsilon2,
                           "noisy_index": j, "required": bar["multiplicity"], "clean_total": total}
    labels, edges = _network(clean, noisy, total, epsilon2)
    indices = {label: index for index, label in enumerate(labels)}
    super_source, super_sink = len(labels), len(labels) + 1
    solver = _Dinic(len(labels) + 2)
    demands = [0] * len(labels)
    references = []
    for source, target, lower, upper in edges:
        u, v = indices[source], indices[target]
        references.append(solver.add(u, v, upper - lower))
        demands[u] -= lower
        demands[v] += lower
    required = 0
    for vertex, demand in enumerate(demands):
        if demand > 0:
            solver.add(super_source, vertex, demand)
            required += demand
        elif demand < 0:
            solver.add(vertex, super_sink, -demand)
    achieved = solver.flow(super_source, super_sink, required)
    if achieved != required:
        reachable = solver.reachable(super_source)
        cut = {label for label, index in indices.items() if index in reachable}
        entering = sum(lower for source, target, lower, _ in edges if source not in cut and target in cut)
        leaving = sum(upper for source, target, _, upper in edges if source in cut and target not in cut)
        if entering <= leaving:
            raise ArithmeticError("infeasible circulation did not produce a strict lower-bound cut")
        return False, {"kind": "lower_bound_cut", "epsilon2": epsilon2,
                       "vertices": [label for label in labels if label in cut],
                       "lower_entering": entering, "upper_leaving": leaving,
                       "deficit": entering - leaving, "required_superflow": required,
                       "achieved_superflow": achieved}
    flow_rows = []
    for (source, target, lower, upper), (vertex, index) in zip(edges, references):
        value = lower + ((upper - lower) - solver.graph[vertex][index].capacity)
        flow_rows.append((source, target, value))
    matches = [{"clean_index": int(source[2:]), "noisy_index": int(target[2:]), "multiplicity": value}
               for source, target, value in flow_rows if source.startswith("C:") and target.startswith("N:") and value]
    clean_flow = [0] * len(clean)
    noisy_flow = [0] * len(noisy)
    for row in matches:
        clean_flow[row["clean_index"]] += row["multiplicity"]
        noisy_flow[row["noisy_index"]] += row["multiplicity"]
    return True, {"matches": matches,
                  "clean_diagonal": [bar["multiplicity"] - clean_flow[i] for i, bar in enumerate(clean)],
                  "noisy_diagonal": [bar["multiplicity"] - noisy_flow[j] for j, bar in enumerate(noisy)],
                  "circulation": {"source_to_clean": clean_flow, "noisy_to_sink": noisy_flow,
                                  "sink_to_source": sum(clean_flow)},
                  "flow_statistics": {"augmentations": solver.augmentations, "bfs_rounds": solver.bfs_rounds}}
