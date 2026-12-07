"""Seventeen finite probes with certified tables, actions and automorphisms.

The six published tables are reused byte for byte.  Every new table is an
explicit group construction, not a list of expected answers for a source
space.  All probes have a verified generating tuple of length at most two.
An automorphism is determined by its values on that tuple; checking every
possible image tuple therefore proves completeness of the automorphism list.

The adapter below reuses the existing orbit and exact permutation-group
algorithms without changing their historical six-probe registry or globals.
"""

from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations, product
from math import lcm

from .q_rank import TargetGroup
from .q_orbits import NAMES, OrbitEngine, generated_subgroup, named_data


TARGETS = ("C2", "C3", "C4", "C8", "C9", "S3", "D8", "D16", "D18",
           "Q8", "Dic3", "Q16", "S4", "A4", "A5", "H27", "Mod27")
ALIASES = {"S2": "C2", "A3": "C3", "D6": "S3", "Dic2": "Q8", "Dic4": "Q16"}
EXPECTED_AUT_ORDERS = dict(zip(TARGETS, (1, 2, 2, 4, 6, 6, 8, 32, 54,
                                        24, 12, 32, 24, 24, 120, 432, 54)))


@dataclass(frozen=True)
class ProbeSpec:
    """A finite group, verified generators and a faithful right action."""

    name: str
    family: str
    target: TargetGroup
    generators: tuple
    action: tuple
    exponent: int

    @property
    def order(self):
        return self.target.order


def element_order(table, element):
    value = 0
    for power in range(1, len(table) + 1):
        value = table[value][element]
        if value == 0:
            return power
    raise ValueError("target element has no bounded finite order")


@lru_cache(maxsize=17)
def probe(name):
    """Construct and validate one canonical probe; aliases do not add tasks."""
    if name in ALIASES:
        return probe(ALIASES[name])
    if name not in TARGETS:
        raise ValueError("unknown expanded probe")
    family = ("cyclic" if name.startswith("C") else
              "dicyclic" if name in ("Q8", "Q16", "Dic3") else
              "dihedral" if name.startswith("D") else
              "symmetric" if name.startswith("S") else
              "alternating" if name.startswith("A") else "extraspecial-odd-p")
    if name in NAMES:
        table, generators, action = named_data(name)
    elif family == "cyclic":
        n = int(name[1:])
        table = tuple(tuple((a+b) % n for b in range(n)) for a in range(n))
        generators, action = (1,), table
    elif name in ("D16", "D18", "Q16", "Dic3"):
        n = {"D16": 8, "D18": 9, "Q16": 4, "Dic3": 3}[name]
        dicyclic = name in ("Q16", "Dic3")
        modulus = 2*n if dicyclic else n
        elements = tuple(product(range(modulus), range(2)))
        index = {value: i for i, value in enumerate(elements)}
        table = tuple(tuple(index[((a + (-1)**b*c + (n*b*d if dicyclic else 0)) % modulus,
                                   (b+d) % 2)]
                            for c, d in elements) for a, b in elements)
        generators = (index[1, 0], index[0, 1])
        # Inverse affine maps have the same right-action convention as D8.
        action = (tuple(tuple(((-1)**b*(x-a)) % modulus for x in range(modulus))
                        for a, b in elements) if not dicyclic else
                  tuple(tuple(table[x][g] for x in range(len(table))) for g in range(len(table))))
    elif name in ("S4", "A4"):
        elements = tuple(p for p in permutations(range(4)) if name == "S4" or
                         sum(p[i] > p[j] for i in range(4) for j in range(i+1, 4)) % 2 == 0)
        index = {value: i for i, value in enumerate(elements)}
        table = tuple(tuple(index[tuple(b[a[x]] for x in range(4))] for b in elements)
                      for a in elements)
        generators = ((index[1, 0, 2, 3], index[1, 2, 3, 0]) if name == "S4" else
                      (index[1, 2, 0, 3], index[1, 0, 3, 2]))
        action = elements
    elif name == "H27":
        elements = tuple(product(range(3), repeat=3))
        index = {value: i for i, value in enumerate(elements)}
        table = tuple(tuple(index[((a+A) % 3, (b+B) % 3, (c+C+a*B) % 3)]
                            for A, B, C in elements) for a, b, c in elements)
        generators = (index[1, 0, 0], index[0, 1, 0])
        points = tuple(product(range(3), repeat=2))
        point_index = {value: i for i, value in enumerate(points)}
        action = tuple(tuple(point_index[((u+a) % 3, (v+c+b*u) % 3)]
                             for u, v in points) for a, b, c in elements)
    else:  # Mod27 = C9 semidirect_4 C3.
        elements = tuple(product(range(9), range(3)))
        index = {value: i for i, value in enumerate(elements)}
        table = tuple(tuple(index[((a+pow(4, b, 9)*c) % 9, (b+d) % 3)]
                            for c, d in elements) for a, b in elements)
        generators = (index[1, 0], index[0, 1])
        action = tuple(tuple((pow(4, (-b) % 3, 9)*(x-a)) % 9 for x in range(9))
                       for a, b in elements)
    target = TargetGroup.from_table(name, table)
    if len(generated_subgroup(target.table, generators)) != target.order:
        raise ValueError("expanded target generators do not generate the table")
    exponent = lcm(*(element_order(target.table, x) for x in range(target.order)))
    return ProbeSpec(name, family, target, tuple(generators), tuple(action), exponent)


def target_group(name):
    return probe(name).target


class ExpandedOrbitEngine(OrbitEngine):
    """Existing exact engine with an explicit seventeen-probe specification.

    No old registry or module global is patched.  Composition and inversion
    tables are rebuilt after installing the complete expanded automorphisms,
    so all inherited transporter operations use this target's actual group.
    """

    def __init__(self, spec, *, assignment_limit=250_000, degree_limit=50_000):
        super().__init__(spec.target, assignment_limit=assignment_limit, degree_limit=degree_limit)
        self.kind = spec.name
        self.target_generators = spec.generators
        self.action = spec.action
        self._check_action()
        if spec.name not in NAMES:
            self.automorphisms = self._all_automorphisms()
        self.aut_complete = True
        identity = tuple(range(self.order))
        if (not self.automorphisms or self.automorphisms[0] != identity or
                len(self.automorphisms) != EXPECTED_AUT_ORDERS[spec.name]):
            raise ValueError("expanded complete automorphism certificate failed")
        lookup = {value: i for i, value in enumerate(self.automorphisms)}
        self.aut_composition = tuple(tuple(lookup[tuple(b[a[x]] for x in range(self.order))]
                                          for b in self.automorphisms) for a in self.automorphisms)
        self.aut_inverses = tuple(next(j for j, value in enumerate(row) if value == 0)
                                 for row in self.aut_composition)


@lru_cache(maxsize=17)
def orbit_engine(name):
    return ExpandedOrbitEngine(probe(name))


def probe_certificate(name):
    spec = probe(name)
    return {"name": spec.name, "family": spec.family, "order": spec.order,
            "exponent": spec.exponent, "table": spec.target.table,
            "inverses": spec.target.inverses, "generating_tuple": spec.generators,
            "faithful_action": spec.action}


def registry_certificate():
    return {name: probe_certificate(name) for name in TARGETS}
