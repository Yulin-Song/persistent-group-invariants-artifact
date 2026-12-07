"""Validate finite simplex births and construct bounded Rips skeleta."""

from dataclasses import dataclass
from itertools import combinations
import json
from math import dist, isfinite
from pathlib import Path

MAX_INPUT_BYTES = 2 * 1024 * 1024
MAX_STAGES = 72
MAX_VERTICES = 1024
MAX_SIMPLICES = 100_000
MAX_SIMPLEX_WIDTH = 9
MAX_POINTS = 96
MAX_METRIC_POINTS = 64
LEGACY_MAX_STAGES = 48
LEGACY_MAX_SIMPLICES = 10_000
MAX_POINT_DIMENSION = 16
MAX_MAGNITUDE = 10**100
# Only metric validation uses this absolute tolerance. Birth tests use <= exactly.
METRIC_TOLERANCE = 2e-12

Scale = int | float
Simplex = tuple[int, ...]


def _number(value: object) -> Scale:
    if type(value) not in (int, float) or abs(value) > MAX_MAGNITUDE or not isfinite(value):
        raise ValueError("expected a finite number with magnitude at most 10^100")
    return value


def _vertex(value: object) -> int:
    if type(value) is not int or not -(2**31) <= value < 2**31:
        raise ValueError("vertex IDs must be signed 32-bit integers")
    return value


def _unique_fields(pairs: list[tuple[str, object]]) -> dict[str, object]:
    fields = {}
    for name, value in pairs:
        if name in fields:
            raise ValueError(f"duplicate JSON field: {name}")
        fields[name] = value
    return fields


def read_document(filename: Path) -> object:
    """Read the shared bounded JSON input format."""
    if not filename.is_file():
        raise ValueError("input must be a regular file")
    with filename.open("rb") as stream:
        data = stream.read(MAX_INPUT_BYTES + 1)
    if len(data) > MAX_INPUT_BYTES:
        raise ValueError(f"input exceeds {MAX_INPUT_BYTES} bytes")
    return json.loads(data.decode("utf-8"), object_pairs_hook=_unique_fields)


def _evaluation_scales(records: object, limit: int) -> tuple[Scale, ...]:
    if not isinstance(records, list) or not 1 <= len(records) <= limit:
        raise ValueError(f"expected between 1 and {limit} evaluation scales")
    scales = tuple(_number(scale) for scale in records)
    if any(left >= right for left, right in zip(scales, scales[1:])):
        raise ValueError("scales must be strictly increasing")
    return scales


def _explicit_births(records: object, simplex_limit: int = LEGACY_MAX_SIMPLICES,
                     vertex_limit: int = MAX_VERTICES) -> dict[Simplex, Scale]:
    if not isinstance(records, list) or not 1 <= len(records) <= simplex_limit:
        raise ValueError(f"expected between 1 and {simplex_limit} simplex records")

    births: dict[Simplex, Scale] = {}
    for record in records:
        if not isinstance(record, list) or len(record) != 2:
            raise ValueError("a simplex record must be [birth, [vertex IDs]]")
        birth, vertices = record
        if not isinstance(vertices, list) or not 1 <= len(vertices) <= MAX_SIMPLEX_WIDTH:
            raise ValueError(f"a simplex must have between 1 and {MAX_SIMPLEX_WIDTH} vertices")
        simplex = tuple(sorted(_vertex(vertex) for vertex in vertices))
        if len(set(simplex)) != len(simplex) or simplex in births:
            raise ValueError(f"repeated vertex or duplicate simplex: {simplex}")
        births[simplex] = _number(birth)

    if sum(len(simplex) == 1 for simplex in births) > vertex_limit:
        raise ValueError(f"vertex count exceeds {vertex_limit}")

    # Checking codimension-one faces suffices. Every smaller face can be
    # reached by successive deletions, and the birth inequalities compose.
    for simplex, birth in births.items():
        if len(simplex) == 1:
            continue
        for face in combinations(simplex, len(simplex) - 1):
            if face not in births or births[face] > birth:
                raise ValueError(f"face {face} of {simplex} is missing or born too late")
    return births


def _point_rows(records: object, point_limit: int = MAX_POINTS) -> list[tuple[Scale, ...]]:
    if not isinstance(records, list) or not 1 <= len(records) <= point_limit:
        raise ValueError(f"expected between 1 and {point_limit} point rows")
    first = records[0]
    if not isinstance(first, list) or not 1 <= len(first) <= MAX_POINT_DIMENSION:
        raise ValueError(f"point dimension must be between 1 and {MAX_POINT_DIMENSION}")

    points = []
    for row in records:
        if not isinstance(row, list) or len(row) != len(first):
            raise ValueError("point rows must have the same dimension")
        points.append(tuple(_number(coordinate) for coordinate in row))
    return points


def validated_distance_matrix(records: object) -> tuple[tuple[Scale, ...], ...]:
    """Validate a finite metric; quantized triangle inequalities allow 2e-12.

    Symmetry, positivity and diagonal zero are exact. The tolerance never
    changes a distance, a critical event, or the closed-Rips birth predicate.
    """
    if not isinstance(records, list) or not 1 <= len(records) <= MAX_METRIC_POINTS:
        raise ValueError(f"expected between 1 and {MAX_METRIC_POINTS} distance rows")
    n = len(records)
    if any(not isinstance(row, list) or len(row) != n for row in records):
        raise ValueError("distance matrix must be square")
    matrix = tuple(tuple(_number(value) for value in row) for row in records)
    for i in range(n):
        if matrix[i][i] != 0:
            raise ValueError("distance matrix diagonal must be zero")
        for j in range(i):
            if matrix[i][j] <= 0 or matrix[i][j] != matrix[j][i]:
                raise ValueError("distance matrix must be positive off diagonal and exactly symmetric")
    for i in range(n):
        for j in range(i):
            for k in range(n):
                if matrix[i][j] > matrix[i][k] + matrix[k][j] + METRIC_TOLERANCE:
                    raise ValueError("distance matrix violates the triangle inequality")
    return matrix


def validated_metric_document(data: object, *, max_stages: int = MAX_STAGES):
    """Return (basepoint, scales, immutable matrix) for schema-2 metric input."""
    if (not isinstance(data, dict) or type(data.get("schema_version")) is not int
            or data["schema_version"] != 2
            or set(data) != {"schema_version", "basepoint", "scales", "distance_matrix"}):
        raise ValueError("expected schema_version 2 with basepoint, scales, distance_matrix")
    if type(max_stages) is not int or not 1 <= max_stages <= MAX_STAGES:
        raise ValueError("unsupported stages limit")
    basepoint = _vertex(data["basepoint"])
    matrix = validated_distance_matrix(data["distance_matrix"])
    if not 0 <= basepoint < len(matrix):
        raise ValueError("metric basepoint must be a matrix vertex")
    scales = _evaluation_scales(data["scales"], min(max_stages, MAX_STAGES))
    if scales[0] < 0:
        raise ValueError("Rips thresholds must be nonnegative")
    return basepoint, scales, matrix


def _rips_births(
    records: object, maximum_scale: Scale, dimension: int, trial_limit: int | None,
    simplex_limit: int = LEGACY_MAX_SIMPLICES, point_limit: int = MAX_POINTS,
) -> dict[Simplex, Scale]:
    points = _point_rows(records, point_limit)
    matrix = tuple(tuple(dist(left, right) for right in points) for left in points)
    return _metric_births(matrix, maximum_scale, dimension, trial_limit, simplex_limit)


def _metric_births(matrix, maximum_scale, dimension, trial_limit, simplex_limit):
    indices = range(len(matrix))
    births: dict[Simplex, Scale] = {(vertex,): 0 for vertex in indices}
    if len(births) > simplex_limit:
        raise ValueError(f"Rips simplex count exceeds {simplex_limit}")
    for u, v in combinations(indices, 2):
        distance = matrix[u][v]
        if distance <= maximum_scale:
            if len(births) >= simplex_limit:
                raise ValueError(f"Rips simplex count exceeds {simplex_limit}")
            births[u, v] = distance

    # Extend only cliques, visiting vertices in increasing order. The diameter
    # is the previous diameter or the largest edge to the added vertex.
    trials = 0

    def extend(clique: Simplex, candidates: tuple[int, ...], diameter: Scale) -> None:
        nonlocal trials
        for offset, vertex in enumerate(candidates):
            trials += 1
            if trial_limit is not None and trials > trial_limit:
                raise ValueError(f"Rips clique trial count exceeds {trial_limit}")
            extended = (*clique, vertex)
            birth = max(diameter, *(births[u, vertex] for u in clique))
            if len(extended) >= 3:
                if len(births) >= simplex_limit:
                    raise ValueError(f"Rips simplex count exceeds {simplex_limit}")
                births[extended] = birth
            if len(extended) <= dimension:
                common = tuple(v for v in candidates[offset + 1:] if (vertex, v) in births)
                extend(extended, common, birth)

    if dimension >= 2:
        for u in indices:
            extend((u,), tuple(v for v in indices[u + 1:] if (u, v) in births), 0)
    return births


@dataclass(frozen=True)
class Filtration:
    """A validated filtration with one vertex based throughout the observation."""

    basepoint: int
    scales: tuple[Scale, ...]
    births: tuple[tuple[Simplex, Scale], ...]
    rips_dimension: int | None = None

    @classmethod
    def read(
        cls, filename: Path, *, rips_dimension: int = 2,
        max_stages: int = LEGACY_MAX_STAGES, clique_trial_limit: int | None = None,
        max_simplices: int = LEGACY_MAX_SIMPLICES, max_points: int = MAX_POINTS,
        max_vertices: int = MAX_VERTICES,
    ) -> "Filtration":
        return cls.from_document(
            read_document(filename),
            rips_dimension=rips_dimension, max_stages=max_stages,
            clique_trial_limit=clique_trial_limit, max_simplices=max_simplices,
            max_points=max_points, max_vertices=max_vertices,
        )

    @classmethod
    def from_document(
        cls, data: object, *, rips_dimension: int = 2,
        max_stages: int = LEGACY_MAX_STAGES, clique_trial_limit: int | None = None,
        max_simplices: int = LEGACY_MAX_SIMPLICES, max_points: int = MAX_POINTS,
        max_vertices: int = MAX_VERTICES,
    ) -> "Filtration":
        for name, value, ceiling in (("stages", max_stages, MAX_STAGES),
                                     ("simplices", max_simplices, MAX_SIMPLICES),
                                     ("points", max_points, MAX_POINTS),
                                     ("vertices", max_vertices, MAX_VERTICES)):
            if type(value) is not int or not 1 <= value <= ceiling:
                raise ValueError(f"unsupported {name} limit")
        if clique_trial_limit is not None and (type(clique_trial_limit) is not int or clique_trial_limit < 1):
            raise ValueError("clique trial limit must be a positive integer")
        if not isinstance(data, dict):
            raise ValueError("input must be a JSON object")
        if data.get("schema_version") == 2 and type(data.get("schema_version")) is int:
            basepoint, scales, matrix = validated_metric_document(data, max_stages=max_stages)
            if type(rips_dimension) is not int or not 1 <= rips_dimension < MAX_SIMPLEX_WIDTH:
                raise ValueError("unsupported Rips skeleton dimension")
            if len(matrix) > min(max_points, max_vertices):
                raise ValueError("metric vertex count exceeds the requested limit")
            births = _metric_births(matrix, scales[-1], rips_dimension, clique_trial_limit, max_simplices)
            return cls(basepoint, scales, tuple(sorted(births.items())), rips_dimension)
        if type(data.get("schema_version")) is not int or data["schema_version"] != 1:
            raise ValueError("expected schema_version 1 or 2")
        common_fields = {"schema_version", "basepoint", "scales"}
        if set(data) not in (common_fields | {"points"}, common_fields | {"simplices"}):
            raise ValueError("expected basepoint, scales, and exactly one of points or simplices")

        basepoint = _vertex(data["basepoint"])
        scales = _evaluation_scales(data["scales"], min(max_stages, MAX_STAGES))

        if "points" in data:
            if scales[0] < 0:
                raise ValueError("Rips thresholds must be nonnegative")
            if type(rips_dimension) is not int or not 1 <= rips_dimension < MAX_SIMPLEX_WIDTH:
                raise ValueError("unsupported Rips skeleton dimension")
            births = _rips_births(data["points"], scales[-1], rips_dimension, clique_trial_limit,
                                  max_simplices, min(max_points, max_vertices))
        else:
            births = _explicit_births(data["simplices"], max_simplices, max_vertices)
        if (basepoint,) not in births or births[basepoint,] > scales[0]:
            raise ValueError("basepoint must be present at the first scale")
        skeleton = rips_dimension if "points" in data else None
        return cls(basepoint, scales, tuple(sorted(births.items())), skeleton)

    def simplices_at(self, stage: int) -> tuple[Simplex, ...]:
        """Return active simplices in lexicographic order."""
        if type(stage) is not int or not 0 <= stage < len(self.scales):
            raise ValueError("invalid stage index")
        scale = self.scales[stage]
        return tuple(simplex for simplex, birth in self.births if birth <= scale)
