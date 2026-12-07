"""Based edge-path presentations and the maps of a nested filtration."""

from collections import deque
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise

from .filtration import Filtration, Simplex

Edge = tuple[int, int]
Word = tuple[int, ...]
MAX_MAP_EDGE_VISITS = 1_000_000


def free_reduce(letters: Iterable[int]) -> Word:
    """Cancel adjacent inverses. The empty word is the identity."""
    stack: list[int] = []
    for letter in letters:
        if stack and stack[-1] == -letter:
            stack.pop()
        elif letter:
            stack.append(letter)
    return tuple(stack)


def _edge(u: int, v: int) -> Edge:
    return (u, v) if u < v else (v, u)


@dataclass(frozen=True)
class _Tree:
    parent: dict[int, int | None]
    depth: dict[int, int]

    def path_to(self, vertex: int) -> list[int]:
        """Return the root-to-vertex path, including both endpoints."""
        path = []
        current: int | None = vertex
        while current is not None:
            path.append(current)
            current = self.parent[current]
        return path[::-1]


def _breadth_first_tree(edges: list[Edge], basepoint: int) -> _Tree:
    neighbors: dict[int, list[int]] = {}
    for u, v in edges:
        neighbors.setdefault(u, []).append(v)
        neighbors.setdefault(v, []).append(u)
    tree = _Tree({basepoint: None}, {basepoint: 0})
    queue = deque([basepoint])
    while queue:
        u = queue.popleft()
        for v in sorted(neighbors.get(u, ())):
            if v not in tree.parent:
                tree.parent[v] = u
                tree.depth[v] = tree.depth[u] + 1
                queue.append(v)
    return tree


@dataclass(frozen=True)
class Presentation:
    """A presentation obtained by contracting a tree in the based component."""

    tree_edges: tuple[Edge, ...]
    generator_edges: tuple[Edge, ...]
    relators: tuple[Word, ...]
    _tree: _Tree
    _letters: dict[Edge, int]

    @classmethod
    def _build(cls, simplices: tuple[Simplex, ...], basepoint: int) -> "Presentation":
        edges = [(s[0], s[1]) for s in simplices if len(s) == 2]
        tree = _breadth_first_tree(edges, basepoint)
        tree_edges = tuple(sorted(
            _edge(v, parent) for v, parent in tree.parent.items() if parent is not None
        ))
        tree_set = set(tree_edges)
        generator_edges = tuple(
            edge for edge in edges if edge[0] in tree.parent and edge not in tree_set
        )
        letters = dict.fromkeys(tree_edges, 0)
        letters.update((edge, index) for index, edge in enumerate(generator_edges, 1))

        # Van Kampen gives one relation per attached triangular disk after
        # contracting the tree. Higher-dimensional cells do not affect pi1.
        relators = []
        for simplex in simplices:
            if len(simplex) == 3 and simplex[0] in tree.parent:
                a, b, c = simplex
                relator = free_reduce((letters[a, b], letters[b, c], -letters[a, c]))
                if relator:
                    relators.append(relator)
        return cls(tree_edges, generator_edges, tuple(relators), tree, letters)

    def encode_edges(self, path: Sequence[int]) -> Word:
        """Read oriented edges in this alphabet, omitting contracted edges."""
        return free_reduce(
            self._letters[_edge(u, v)] * (1 if u < v else -1) for u, v in pairwise(path)
        )

    def encode_based_path(self, path: Sequence[int]) -> Word:
        """Close a fixed-endpoint path using the two rooted tree paths."""
        if not path or path[0] not in self._tree.parent or path[-1] not in self._tree.parent:
            raise ValueError("path endpoints must lie in the basepoint component")
        if any(u != v and _edge(u, v) not in self._letters for u, v in pairwise(path)):
            raise ValueError("path uses an edge absent from the basepoint component")
        # Constant steps are removed before encoding edges. Both endpoints
        # are retained by the tree-path concatenation.
        vertices = [path[0], *(v for u, v in pairwise(path) if u != v)]
        return_path = list(reversed(self._tree.path_to(vertices[-1])[:-1]))
        loop = self._tree.path_to(vertices[0]) + vertices[1:] + return_path
        return self.encode_edges(loop)

    def _loop_work(self) -> int:
        return sum(self._tree.depth[u] + 1 + self._tree.depth[v]
                   for u, v in self.generator_edges)

    def _images_in(self, target: "Presentation") -> tuple[Word, ...]:
        # The generator for u -> v is a *based loop*. Source tree edges can
        # survive contraction in the target, so encode both source tree paths.
        return tuple(
            target.encode_edges(self._tree.path_to(u) + self._tree.path_to(v)[::-1])
            for u, v in self.generator_edges
        )


@dataclass(frozen=True)
class PersistentPi1:
    """Finite presentations together with inclusion-induced maps."""

    filtration: Filtration
    stages: tuple[Presentation, ...]

    @classmethod
    def build(cls, filtration: Filtration) -> "PersistentPi1":
        return cls(filtration, tuple(
            Presentation._build(filtration.simplices_at(i), filtration.basepoint)
            for i in range(len(filtration.scales))
        ))

    def image_words(self, source: int, target: int) -> tuple[Word, ...]:
        """Encode the actual inclusion of two stages of this filtration."""
        if type(source) is not int or type(target) is not int or not 0 <= source <= target < len(self.stages):
            raise ValueError("stage pair must satisfy 0 <= source <= target < stage count")
        if self.stages[source]._loop_work() > MAX_MAP_EDGE_VISITS:
            raise ValueError(f"map exceeds {MAX_MAP_EDGE_VISITS} source-loop edge visits")
        return self.stages[source]._images_in(self.stages[target])

    def to_document(self) -> dict:
        """Serialize stage presentations and the maps between adjacent stages."""
        if sum(stage._loop_work() for stage in self.stages[:-1]) > MAX_MAP_EDGE_VISITS:
            raise ValueError(f"diagram exceeds {MAX_MAP_EDGE_VISITS} source-loop edge visits")
        return {
            "schema_version": 1,
            "invariant": "pi1",
            "basepoint": self.filtration.basepoint,
            "stages": [
                {
                    "scale": scale,
                    "tree_edges": stage.tree_edges,
                    "generator_edges": stage.generator_edges,
                    "relators": stage.relators,
                }
                for scale, stage in zip(self.filtration.scales, self.stages, strict=True)
            ],
            "maps": [
                {"source": i, "target": i + 1, "images": source._images_in(target)}
                for i, (source, target) in enumerate(pairwise(self.stages))
            ],
        }
