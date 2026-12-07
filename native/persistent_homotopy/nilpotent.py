"""Exact class-one and class-two quotients and lower-central persistence."""

from dataclasses import dataclass
from itertools import combinations
from typing import Sequence

from sympy import Matrix, Rational, ZZ, __version__ as SYMPY_VERSION, eye
from sympy.matrices.normalforms import smith_normal_decomp, smith_normal_form

from .barcode import intervals
from .filtration import Filtration, Scale
from .pi1 import Word, free_reduce
from .presentations import simplify, substitute

REQUIRED_SYMPY = "1.14.0"
MAX_STAGES = 16
MAX_RAW_GENERATORS = 32
MAX_GENERATORS = 12
MAX_RELATORS = 64
MAX_WORD_LETTERS = 10_000
MAX_SIMPLIFICATION_VISITS = 1_000_000


def _columns(height: int, columns: Sequence[Sequence]) -> Matrix:
    return Matrix(height, len(columns), lambda row, column: columns[column][row])


def _exponents(word: Word, generators: int) -> list[int]:
    counts = [0] * generators
    for letter in word:
        counts[abs(letter) - 1] += 1 if letter > 0 else -1
    return counts


def _commutator(left: Word, right: Word) -> Word:
    """Use the convention [x,y] = xyx^-1 y^-1."""
    return free_reduce((*left, *right, *(-a for a in reversed(left)), *(-a for a in reversed(right))))


def _class_relators(generators: int, bound: int) -> tuple[Word, ...]:
    commutators = tuple(_commutator((i,), (j,))
                        for i, j in combinations(range(1, generators + 1), 2))
    if bound == 1:
        return commutators
    return tuple(_commutator(commutator, (k,)) for commutator in commutators
                 for k in range(1, generators + 1))


def _collect(word: Word, generators: int, pairs: tuple[tuple[int, int], ...]):
    """Collect into ordered generator powers and central commutator powers."""
    exponent = [0] * generators
    central = [0] * len(pairs)
    for letter in word:
        index = abs(letter) - 1
        sign = 1 if letter > 0 else -1
        # Moving the new letter x_i past existing x_j powers (i < j)
        # contributes -sign * exponent[j] to the c_ij coordinate.
        for position, (i, j) in enumerate(pairs):
            if i == index:
                central[position] -= sign * exponent[j]
        exponent[index] += sign
    return exponent, central


def _integer_kernel(matrix: Matrix) -> Matrix:
    """Return a saturated integer kernel using the unimodular right transform."""
    if not matrix.rows or not matrix.cols:
        return eye(matrix.cols)
    diagonal, _, transform = smith_normal_decomp(matrix, domain=ZZ)
    rank = sum(diagonal[i, i] != 0 for i in range(min(diagonal.shape)))
    # Every integral vector is uniquely T*b. The zero diagonal positions
    # are exactly the free coordinates of b satisfying A*T*b = 0.
    return transform[:, rank:]


def _central_relations(relators: tuple[Word, ...], generators: int, exponents: Matrix) -> Matrix:
    pairs = tuple(combinations(range(generators), 2))
    forms = [_collect(relator, generators, pairs) for relator in relators]
    kernel = _integer_kernel(exponents)
    relations = []

    # Conjugating r_j by x_i adds the central commutator e_i wedge v_j.
    for v, _ in forms:
        for index in range(generators):
            relation = [(v[j] if i == index else 0) - (v[i] if j == index else 0)
                        for i, j in pairs]
            if any(relation):
                relations.append(relation)

    for column in range(kernel.cols):
        total_v = [0] * generators
        total_z = [0] * len(pairs)
        for row, (v, z) in enumerate(forms):
            power = int(kernel[row, column])
            if power == 0:
                continue
            scaled = [power * value for value in v]
            triangular = power * (power - 1) // 2
            for position, (i, j) in enumerate(pairs):
                # Collect r^power, then multiply it into the prefix. The
                # binomial term is valid for negative powers as well.
                total_z[position] += (power * z[position] - triangular * v[j] * v[i]
                                      - total_v[j] * scaled[i])
            total_v = [left + right for left, right in zip(total_v, scaled, strict=True)]
        if any(total_v):
            raise ValueError("integer kernel produced a noncentral relator product")
        if any(total_z):
            relations.append(total_z)

    return _columns(len(pairs), relations)


def _integer_factor(relations: Matrix) -> dict:
    diagonal = smith_normal_form(relations, domain=ZZ)
    nonzero = [abs(int(diagonal[i, i])) for i in range(min(diagonal.shape)) if diagonal[i, i]]
    return {
        "free_rank": relations.rows - len(nonzero),
        "torsion_invariant_factors": [value for value in nonzero if value > 1],
    }


@dataclass(frozen=True)
class _RationalQuotient:
    """Quotient of a rational vector space by the column span of relations."""

    rows: Matrix
    pivots: tuple[int, ...]
    free: tuple[int, ...]

    @classmethod
    def build(cls, relations: Matrix) -> "_RationalQuotient":
        rows, pivots = relations.T.rref()
        free = tuple(index for index in range(relations.rows) if index not in pivots)
        return cls(rows, pivots, free)

    def project(self, vector: Matrix) -> list:
        # In RREF each pivot coordinate can be canceled independently.
        return [vector[index] - sum(vector[pivot] * self.rows[row, index]
                                    for row, pivot in enumerate(self.pivots))
                for index in self.free]


def _exterior_square(matrix: Matrix) -> Matrix:
    """On a pair of basis vectors, the coefficients are the 2x2 minors."""
    source = tuple(combinations(range(matrix.cols), 2))
    target = tuple(combinations(range(matrix.rows), 2))

    def coefficient(row: int, column: int):
        i, j = target[row]
        u, v = source[column]
        return matrix[i, u] * matrix[j, v] - matrix[i, v] * matrix[j, u]

    return Matrix(len(target), len(source), coefficient)


def _rational_map(source: _RationalQuotient, target: _RationalQuotient, matrix: Matrix) -> Matrix:
    return _columns(len(target.free), [target.project(matrix[:, index]) for index in source.free])


def _linear_summary(scales: tuple[Scale, ...], quotients: list[_RationalQuotient],
                    maps: list[Matrix]) -> dict:
    dimensions = [len(quotient.free) for quotient in quotients]
    ranks = []
    for source, dimension in enumerate(dimensions):
        row = [dimension]
        image = eye(dimension)
        for matrix in maps[source:]:
            image = matrix * image
            row.append(image.rank())
        ranks.append(row)

    def fraction(value) -> str:
        number = Rational(value)
        return f"{number.p}/{number.q}"

    return {
        "rational_dimensions": dimensions,
        "rational_maps": [
            {"source": i, "target": i + 1,
             "matrix": [[fraction(value) for value in row] for row in matrix.tolist()]}
            for i, matrix in enumerate(maps)
        ],
        "rank_invariant": ranks,
        "barcode": intervals(scales, ranks),
    }


def _layer(degree: int, scales: tuple[Scale, ...], relations: list[Matrix],
           exponent_maps: list[Matrix]) -> dict:
    quotients = [_RationalQuotient.build(matrix) for matrix in relations]
    maps = [
        _rational_map(quotients[i], quotients[i + 1], matrix)
        for i, matrix in enumerate(exponent_maps)
    ]
    return {
        "degree": degree,
        "integer_factors": [_integer_factor(matrix) for matrix in relations],
        **_linear_summary(scales, quotients, maps),
    }


def nilpotent_quotients(filtration: Filtration, class_bound: int = 2, *,
                       pi1_method: str = "spanning-tree") -> dict:
    """Compute the bounded quotient diagram and its first lower-central layers."""
    if SYMPY_VERSION != REQUIRED_SYMPY:
        raise ValueError(f"nilpotent quotients require SymPy {REQUIRED_SYMPY}")
    if type(class_bound) is not int or class_bound not in (1, 2):
        raise ValueError("nilpotent class must be 1 or 2")
    if len(filtration.scales) > MAX_STAGES:
        raise ValueError(f"nilpotent quotients require at most {MAX_STAGES} stages")

    from .morse_pi1 import build_pi1
    diagram = build_pi1(filtration, pi1_method)
    presentations = []
    for stage in diagram.stages:
        raw_count = len(stage.generator_edges)
        if raw_count > MAX_RAW_GENERATORS or len(stage.relators) > MAX_RELATORS:
            raise ValueError("nilpotent input exceeds the raw generator or input relator limit")
        if sum(map(len, stage.relators)) > MAX_WORD_LETTERS:
            raise ValueError("nilpotent input relators exceed the letter limit")
        working = simplify(raw_count, stage.relators, max_visits=MAX_SIMPLIFICATION_VISITS,
                           max_letters=MAX_WORD_LETTERS)
        if len(working.retained) > MAX_GENERATORS:
            raise ValueError("nilpotent input exceeds the retained generator limit")
        presentations.append(working)

    pi1 = diagram.to_document()
    generators = [len(stage.retained) for stage in presentations]
    exponent_maps = []
    word_maps = []
    for i, mapping in enumerate(pi1["maps"]):
        raw_images = mapping["images"]
        if sum(map(len, raw_images)) > MAX_WORD_LETTERS:
            raise ValueError("nilpotent input map exceeds the letter limit")
        # Retained source letters lift to the same original letters. Read
        # their raw images in the simplified target presentation.
        images = substitute((raw_images[g - 1] for g in presentations[i].retained),
                            presentations[i + 1].original_images, MAX_WORD_LETTERS)
        word_maps.append({"source": i, "target": i + 1, "images": images})
        exponent_maps.append(_columns(generators[i + 1],
                                      [_exponents(word, generators[i + 1]) for word in images]))

    first = [
        _columns(count, [_exponents(word, count) for word in stage.relators])
        for count, stage in zip(generators, presentations, strict=True)
    ]
    layers = [_layer(1, filtration.scales, first, exponent_maps)]
    if class_bound == 2:
        second = [
            _central_relations(stage.relators, count, matrix)
            for stage, count, matrix in zip(presentations, generators, first, strict=True)
        ]
        layers.append(_layer(2, filtration.scales, second,
                             [_exterior_square(matrix) for matrix in exponent_maps]))

    quotient_presentations = [
        {
            **{key: value for key, value in stage.items() if key != "morse_certificate"},
            "original_generator_edges": stage["generator_edges"],
            "original_generator_images": working.original_images,
            "generator_edges": tuple(stage["generator_edges"][index - 1] for index in working.retained),
            "relators": working.relators + _class_relators(count, class_bound),
        }
        for stage, working, count in zip(pi1["stages"], presentations, generators, strict=True)
    ]
    return {
        "schema_version": 1,
        "invariant": "nilpotent",
        **({"pi1_method": "morse", "source_pi1": pi1} if pi1_method == "morse" else {}),
        "class": class_bound,
        "scales": filtration.scales,
        "quotient_presentations": quotient_presentations,
        "maps": word_maps,
        "layers": layers,
    }
