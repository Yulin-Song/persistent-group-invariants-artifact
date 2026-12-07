"""Exact fixed-endpoint comparisons on certified group presentations."""

from dataclasses import dataclass
from fractions import Fraction
from itertools import combinations
import json
from pathlib import Path

from .filtration import Filtration, MAX_INPUT_BYTES, _unique_fields, _vertex
from .pi1 import PersistentPi1, Presentation, Word
from .presentations import simplify, substitute

MAX_STAGES = 16
MAX_PATHS = 32
MAX_PATH_VERTICES = 4096
MAX_RAW_GENERATORS = 32
MAX_GENERATORS = 12
MAX_RELATORS = 64
MAX_LETTERS = 10_000
MAX_SUBSTITUTION_VISITS = 1_000_000


@dataclass(frozen=True)
class MarkedPaths:
    source_stage: int
    ids: tuple[str, ...]
    paths: tuple[tuple[int, ...], ...]
    reference: str | None

    @classmethod
    def read(cls, filename: Path) -> "MarkedPaths":
        if not filename.is_file():
            raise ValueError("path input must be a regular file")
        with filename.open("rb") as stream:
            raw = stream.read(MAX_INPUT_BYTES + 1)
        if len(raw) > MAX_INPUT_BYTES:
            raise ValueError(f"path input exceeds {MAX_INPUT_BYTES} bytes")
        return cls.from_document(json.loads(raw.decode("utf-8"), object_pairs_hook=_unique_fields))

    @classmethod
    def from_document(cls, data: object) -> "MarkedPaths":
        if (not isinstance(data, dict) or set(data) != {"schema_version", "source_stage", "reference", "paths"}
                or type(data["schema_version"]) is not int or data["schema_version"] != 1):
            raise ValueError("path input must use schema 1 with source_stage, reference and paths")
        stage = data["source_stage"]
        if type(stage) is not int or stage < 0:
            raise ValueError("source_stage must be a nonnegative stage index")
        records = data["paths"]
        if not isinstance(records, list) or not 1 <= len(records) <= MAX_PATHS:
            raise ValueError(f"expected between 1 and {MAX_PATHS} marked paths")

        ids = []
        paths = []
        for record in records:
            if not isinstance(record, dict) or set(record) != {"id", "vertices"}:
                raise ValueError("each marked path must have id and vertices")
            identifier = record["id"]
            vertices = record["vertices"]
            if not isinstance(identifier, str) or not 1 <= len(identifier) <= 64 or identifier in ids:
                raise ValueError("path IDs must be distinct strings of 1 to 64 characters")
            if not isinstance(vertices, list) or not 1 <= len(vertices) <= MAX_PATH_VERTICES:
                raise ValueError(f"each path must have between 1 and {MAX_PATH_VERTICES} vertices")
            ids.append(identifier)
            paths.append(tuple(_vertex(vertex) for vertex in vertices))
        endpoints = {(path[0], path[-1]) for path in paths}
        if len(endpoints) != 1:
            raise ValueError("marked paths must share the same ordered endpoints")

        reference = data["reference"]
        if reference is not None and reference not in ids:
            raise ValueError("reference must name a listed path or be null")
        return cls(stage, tuple(ids), tuple(paths), reference)


def _commutator_pair(word: Word) -> tuple[int, int] | None:
    """Recognize a basic commutator up to cyclic permutation and inversion."""
    first, last = 0, len(word)
    while last - first >= 2 and word[first] == -word[last - 1]:
        first += 1
        last -= 1
    if last - first != 4:
        return None
    x, y, z, w = word[first:last]
    if x != -z or y != -w or abs(x) == abs(y):
        return None
    return min(abs(x), abs(y)), max(abs(x), abs(y))


def _abelian_forms(relators: tuple[Word, ...], words: tuple[Word, ...], count: int):
    try:
        from sympy import Matrix, ZZ, __version__ as version
        from sympy.matrices.normalforms import smith_normal_decomp
        from .nilpotent import REQUIRED_SYMPY, _columns, _exponents
    except ImportError as error:
        raise ValueError("abelian path forms require SymPy 1.14.0") from error
    if version != REQUIRED_SYMPY:
        raise ValueError(f"abelian path forms require SymPy {REQUIRED_SYMPY}")

    relations = _columns(count, [_exponents(word, count) for word in relators])
    diagonal, transform, _ = smith_normal_decomp(relations, domain=ZZ)
    orders = [abs(int(diagonal[i, i])) if i < diagonal.cols else 0 for i in range(count)]
    forms = []
    for word in words:
        coordinates = transform * Matrix(_exponents(word, count))
        forms.append(tuple(int(value) % order if order else int(value)
                           for value, order in zip(coordinates, orders, strict=True)))
    return tuple(forms)


def _classify(stage: Presentation, paths: tuple[tuple[int, ...], ...]) -> dict:
    count = len(stage.generator_edges)
    if count > MAX_RAW_GENERATORS or len(stage.relators) > MAX_RELATORS:
        raise ValueError("marked-path input exceeds the generator or relator limit")
    if sum(map(len, stage.relators)) > MAX_LETTERS:
        raise ValueError("marked-path relators exceed the letter limit")
    working = simplify(count, stage.relators, max_visits=MAX_SUBSTITUTION_VISITS,
                       max_letters=MAX_LETTERS)
    count = len(working.retained)
    if count > MAX_GENERATORS:
        raise ValueError("marked-path input exceeds the retained generator limit")

    original = tuple(stage.encode_based_path(path) for path in paths)
    if any(len(word) > MAX_LETTERS for word in original):
        raise ValueError("original path word exceeds the letter limit")
    words = substitute(original, working.original_images, working.remaining_visits)
    if any(len(word) > MAX_LETTERS for word in words):
        raise ValueError("transformed path word exceeds the letter limit")

    if not working.relators:
        return {"normal_form_type": "free", "forms": words}
    proved_commuting = {_commutator_pair(relator) for relator in working.relators}
    if not set(combinations(range(1, count + 1), 2)) <= proved_commuting:
        raise ValueError("path group lacks a certified free or abelian normal form")
    return {
        "normal_form_type": "abelian",
        "forms": _abelian_forms(working.relators, words, count),
    }


def _classifications(filtration: Filtration, marks: MarkedPaths) -> list[dict]:
    if len(filtration.scales) > MAX_STAGES:
        raise ValueError(f"marked-path computations require at most {MAX_STAGES} stages")
    if not 0 <= marks.source_stage < len(filtration.scales):
        raise ValueError("source_stage is outside the filtration")
    diagram = PersistentPi1.build(filtration)
    return [
        {"stage": i, "scale": filtration.scales[i], **_classify(diagram.stages[i], marks.paths)}
        for i in range(marks.source_stage, len(diagram.stages))
    ]


def marked_path_invariant(filtration: Filtration, marks: MarkedPaths) -> dict:
    """Classify each path and report first equality with a fixed reference."""
    if marks.reference is None:
        raise ValueError("marked-paths requires a reference ID")
    reference = marks.ids.index(marks.reference)
    stages = _classifications(filtration, marks)
    equality = {}
    for stage in stages:
        forms = stage["forms"]
        for identifier, form in zip(marks.ids, forms, strict=True):
            if form == forms[reference]:
                equality.setdefault(identifier, stage["scale"])
    return {
        "schema_version": 1,
        "invariant": "marked-paths",
        "source_stage": marks.source_stage,
        "ids": marks.ids,
        "reference": marks.reference,
        "stages": stages,
        "first_equal_reference": [equality.get(identifier) for identifier in marks.ids],
    }


def loop_merges(filtration: Filtration, marks: MarkedPaths) -> dict:
    """Compute merge scales, censored distances and the nested partitions."""
    if marks.paths[0][0] != marks.paths[0][-1]:
        raise ValueError("loop-merges requires loops with a common endpoint")
    stages = _classifications(filtration, marks)
    count = len(marks.ids)
    times = [[None] * count for _ in range(count)]
    partitions = []
    for stage in stages:
        by_form = {}
        for i, form in enumerate(stage["forms"]):
            by_form.setdefault(form, []).append(i)
        for block in by_form.values():
            for left in block:
                for right in block:
                    if times[left][right] is None:
                        times[left][right] = stage["scale"]
        blocks = [[marks.ids[i] for i in block] for block in by_form.values()]
        if not partitions or blocks != partitions[-1]["blocks"]:
            partitions.append({"scale": stage["scale"], "blocks": blocks})
    origin = Fraction(stages[0]["scale"])

    def elapsed(value):
        if value is None:
            return None
        # Preserve a positive elapsed time when an exact integer scale
        # lies between adjacent large floating-point values.
        difference = Fraction(value) - origin
        return difference.numerator if difference.denominator == 1 else float(difference)

    return {
        "schema_version": 1,
        "invariant": "loop-merges",
        "source_stage": marks.source_stage,
        "ids": marks.ids,
        "merge_times": times,
        "distances": [[elapsed(value) for value in row] for row in times],
        "partitions": partitions,
    }
