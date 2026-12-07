"""Certified ALL-Hom orbit coordinates and exact induced-image orders.

An automorphism of Q changes no kernel. One representative of every orbit
therefore describes the same residual quotient. Transporters reconstruct the
actual induced maps; they are compared on attainable values, not outside the
image of a nonsurjective homomorphism. See qrank/ALGEBRA.md for full proofs.
"""

from array import array
from collections import Counter, defaultdict, deque
from functools import lru_cache
from itertools import permutations, product

from sympy.combinatorics import Permutation, PermutationGroup

NAMES = ("C2", "C3", "S3", "A5", "Q8", "D8")


@lru_cache(maxsize=6)
def named_data(name):
    """Return a canonical table, a generating tuple and a faithful right action."""
    if name in ("C2", "C3"):
        n = int(name[1:])
        table = tuple(tuple((a+b) % n for b in range(n)) for a in range(n))
        return table, (1,), tuple(tuple((x+a) % n for x in range(n)) for a in range(n))
    if name in ("S3", "A5"):
        n = 3 if name == "S3" else 5
        elements = tuple(p for p in permutations(range(n)) if name == "S3" or
                         sum(p[i] > p[j] for i in range(n) for j in range(i+1, n)) % 2 == 0)
        index = {p: i for i, p in enumerate(elements)}
        table = tuple(tuple(index[tuple(b[a[x]] for x in range(n))] for b in elements)
                      for a in elements)
        generators = ((index[(1, 0, 2)], index[(1, 2, 0)]) if n == 3 else
                      (index[(1, 2, 0, 3, 4)], index[(1, 2, 3, 4, 0)]))
        return table, generators, elements
    if name == "D8":
        elements = tuple(product(range(4), range(2)))
        table = tuple(tuple(elements.index(((a + (-1)**b*c) % 4, (b+d) % 2))
                            for c, d in elements) for a, b in elements)
        # Inverse affine maps give a right action for this table convention.
        action = tuple(tuple(((-1)**b*(x-a)) % 4 for x in range(4)) for a, b in elements)
        return table, (2, 1), action
    if name == "Q8":
        elements = tuple((s, a) for a in range(4) for s in (1, -1))
        index = {p: i for i, p in enumerate(elements)}
        def multiply(x, y):
            s, a = x
            t, b = y
            if a == 0:
                return s*t, b
            if b == 0:
                return s*t, a
            if a == b:
                return -s*t, 0
            return s*t*(1 if (a, b) in ((1, 2), (2, 3), (3, 1)) else -1), 6-a-b
        table = tuple(tuple(index[multiply(a, b)] for b in elements) for a in elements)
        action = tuple(tuple(table[x][a] for x in range(8)) for a in range(8))
        return table, (2, 4), action
    raise ValueError("unknown named finite target")


def generated_subgroup(table, generators):
    """Finite closure by positive multiplication; inverses follow by finiteness."""
    generators = tuple(set(generators))
    seen = {0}
    queue = deque([0])
    while queue:
        x = queue.popleft()
        for g in generators:
            y = table[x][g]
            if y not in seen:
                seen.add(y)
                queue.append(y)
    return tuple(sorted(seen))


def unit_trivial_certificate(generators, relators):
    """Return a replayable monotone unit-elimination proof, or None.

    A step is permitted only when all other occurrences in one ORIGINAL
    relator are already known to be identity and exactly one letter remains.
    No torsion relation x*x=1 is mistaken for a unit relation.
    """
    known = set()
    affected = defaultdict(list)
    counts = [Counter(abs(x) for x in word) for word in relators]
    for i, row in enumerate(counts):
        for g in row:
            affected[g].append(i)
    ready = deque(i for i, row in enumerate(counts) if len(row) == 1)
    steps = []
    while ready:
        i = ready.popleft()
        row = counts[i]
        if len(row) != 1:
            continue
        (g, occurrences), = row.items()
        if occurrences != 1 or g in known:
            continue
        known.add(g)
        steps.append((i, g))
        for j in affected[g]:
            del counts[j][g]
            if len(counts[j]) == 1:
                ready.append(j)
    return tuple(steps) if len(known) == generators else None


def verify_unit_certificate(generators, relators, steps):
    known = set()
    for i, g in steps:
        if (type(i) is not int or type(g) is not int or not 0 <= i < len(relators)
                or not 1 <= g <= generators or g in known):
            raise ValueError("invalid unit triviality certificate step")
        remaining = [x for x in relators[i] if abs(x) not in known]
        if len(remaining) != 1 or abs(remaining[0]) != g:
            raise ValueError("unit triviality certificate is not justified by its original relator")
        known.add(g)
    if known != set(range(1, generators+1)):
        raise ValueError("unit triviality certificate is incomplete")
    return True


class OrbitPartition:
    """Complete finite Cartesian partition, shared by presentations of rank d."""
    def __init__(self, engine, generators, limit):
        if type(generators) is not int or not 0 <= generators <= 10_000:
            raise ValueError("orbit generator count must be between0 and10000")
        q = engine.order
        states = 1
        for _ in range(generators):
            states *= q
            if states > limit:
                raise ValueError(f"finite-probe assignment search exceeds {limit} states")
        self.generators = generators
        self.states = states
        self.representatives = []
        self.sizes = []
        self.stabilizers = []
        missing = 2**32-1
        self.orbit_ids = array('I', [missing]) * states
        self.transporter_ids = array('I', [0]) * states
        for code, row in enumerate(product(range(q), repeat=generators)):
            if self.orbit_ids[code] != missing:
                continue
            orbit = len(self.representatives)
            self.representatives.append(row)
            members = set()
            stabilizer = []
            for a, auto in enumerate(engine.automorphisms):
                image = tuple(auto[x] for x in row)
                index = self.encode(image, q)
                members.add(index)
                if image == row:
                    stabilizer.append(a)
                if self.orbit_ids[index] == missing:
                    self.orbit_ids[index] = orbit
                    self.transporter_ids[index] = a
                elif self.orbit_ids[index] != orbit:
                    raise ValueError("automorphism orbit partition overlaps")
            if len(members)*len(stabilizer) != len(engine.automorphisms):
                raise ValueError("orbit-stabilizer certificate failed")
            self.sizes.append(len(members))
            self.stabilizers.append(tuple(stabilizer))
        if sum(self.sizes) != states or missing in self.orbit_ids:
            raise ValueError("automorphism orbit coverage is incomplete")
        self.representatives = tuple(self.representatives)

    @staticmethod
    def encode(row, q):
        code = 0
        for x in row:
            code = code*q+x
        return code

    def locate(self, row, q):
        if len(row) != self.generators or any(type(x) is not int or not 0 <= x < q for x in row):
            raise ValueError("invalid compact assignment for orbit locator")
        code = self.encode(row, q)
        return self.orbit_ids[code], self.transporter_ids[code]

    def certificate(self):
        return {"generators": self.generators, "raw_candidate_count": self.states,
                "representatives": self.representatives, "orbit_sizes": self.sizes,
                "stabilizer_automorphisms": self.stabilizers,
                "coverage": "disjoint-full-Cartesian-automorphism-orbits"}


class OrbitEngine:
    """Target certificates, shared orbit locators and exact image-order cache."""
    def __init__(self, target, *, assignment_limit=250_000, degree_limit=50_000):
        if (type(assignment_limit) is not int or assignment_limit < 1
                or type(degree_limit) is not int or degree_limit < 1):
            raise ValueError("orbit assignment and degree limits must be positive integers")
        self.table = target.table
        self.inverses = target.inverses
        self.order = target.order
        self.assignment_limit = assignment_limit
        self.degree_limit = degree_limit
        self.kind = None
        self.target_generators = ()
        for name in NAMES:
            table, gens, action = named_data(name)
            if table == self.table:
                self.kind, self.target_generators, self.action = name, gens, action
                break
        if self.kind is None:
            self.action = tuple(tuple(self.table[x][g] for x in range(self.order))
                                for g in range(self.order))
        self._check_action()
        self.automorphisms = self._all_automorphisms() if self.kind else (tuple(range(self.order)),)
        self.aut_complete = self.kind is not None
        lookup = {a: i for i, a in enumerate(self.automorphisms)}
        # Identity is first in the lexicographically sorted set of permutations.
        if self.automorphisms[0] != tuple(range(self.order)):
            raise ValueError("automorphism identity is missing")
        self.aut_composition = tuple(tuple(lookup[tuple(b[a[x]] for x in range(self.order))]
                                          for b in self.automorphisms) for a in self.automorphisms)
        self.aut_inverses = tuple(next(j for j, value in enumerate(row) if value == 0)
                                 for row in self.aut_composition)
        self._partitions = {}
        self._orders = {}
        self._subgroups = {}
        self.cache_hits = 0
        self.simple_certificate = self._simple_certificate() if self.kind == "A5" else None

    def _check_action(self):
        d = len(self.action[0])
        if (len(self.action) != self.order or len(set(self.action)) != self.order
                or any(sorted(p) != list(range(d)) for p in self.action)
                or any(tuple(self.action[b][self.action[a][x]] for x in range(d))
                       != self.action[self.table[a][b]]
                       for a in range(self.order) for b in range(self.order))):
            raise ValueError("target action is not a faithful table homomorphism")

    def _all_automorphisms(self):
        words = {0: ()}
        queue = deque([0])
        while queue:
            x = queue.popleft()
            for k, g in enumerate(self.target_generators):
                y = self.table[x][g]
                if y not in words:
                    words[y] = words[x]+(k,)
                    queue.append(y)
        if len(words) != self.order:
            raise ValueError("target generating tuple does not generate Q")
        result = []
        for images in product(range(self.order), repeat=len(self.target_generators)):
            mapping = []
            for x in range(self.order):
                value = 0
                for k in words[x]:
                    value = self.table[value][images[k]]
                mapping.append(value)
            if len(set(mapping)) != self.order:
                continue
            if all(mapping[self.table[a][b]] == self.table[mapping[a]][mapping[b]]
                   for a in range(self.order) for b in range(self.order)):
                result.append(tuple(mapping))
        return tuple(sorted(set(result)))

    def _commutator(self, a, b):
        t, inv = self.table, self.inverses
        return t[t[t[inv[a]][inv[b]]][a]][b]

    def _simple_certificate(self):
        sizes = []
        for x in range(1, self.order):
            conjugates = [self.table[self.table[self.inverses[g]][x]][g]
                          for g in range(self.order)]
            sizes.append(len(generated_subgroup(self.table, conjugates)))
        derived = generated_subgroup(self.table, [self._commutator(a, b)
                                                for a in range(self.order) for b in range(self.order)])
        if any(n != self.order for n in sizes) or len(derived) != self.order:
            raise ValueError("A5 simplicity/perfection certificate failed")
        return {"nonidentity_normal_closure_orders": sizes, "derived_subgroup": derived}

    def partition(self, generators):
        if generators not in self._partitions:
            self._partitions[generators] = OrbitPartition(self, generators, self.assignment_limit)
        return self._partitions[generators]

    def certificate(self):
        return {"canonical_table_kind": self.kind, "faithful_action": self.action,
                "action_degree": len(self.action[0]), "automorphisms": self.automorphisms,
                "automorphism_inverse_ids": self.aut_inverses,
                "automorphism_completeness": self.aut_complete,
                "completeness_generating_tuple": self.target_generators,
                "completeness_candidate_count": self.order**len(self.target_generators) if self.kind else None,
                "automorphism_group_order": len(self.automorphisms),
                "A5_simple_perfect_certificate": self.simple_certificate}

    def _image_certificate(self, row):
        if row not in self._subgroups:
            subgroup = generated_subgroup(self.table, row)
            series = [subgroup]
            while len(series[-1]) > 1:
                previous = series[-1]
                derived = generated_subgroup(self.table, [self._commutator(a, b)
                                                         for a in previous for b in previous])
                if derived == previous:
                    break
                series.append(derived)
            self._subgroups[row] = {"image_elements": subgroup, "derived_series": series,
                                    "solvable": len(series[-1]) == 1}
        return self._subgroups[row]

    def evaluation_image(self, representatives):
        """Order on selected source coordinates, with full replayable generators.

        For A5, distinct epi orbit coordinates give a product of simple groups.
        Proper-coordinate images are independently checked solvable. Goursat
        then splits off the simple product, for arbitrary presented sources too.
        """
        rows = tuple(tuple(r) for r in representatives)
        if rows in self._orders:
            self.cache_hits += 1
            return self._orders[rows]
        d = len(rows[0]) if rows else 0
        if any(len(r) != d or any(type(x) is not int or not 0 <= x < self.order for x in r) for r in rows):
            raise ValueError("invalid selected representative coordinates")
        vectors = tuple(tuple(r[k] for r in rows) for k in range(d))
        active = [i for i, row in enumerate(rows) if any(row)]
        epi, proper_certificates = [], []
        if self.kind == "A5":
            # The caller must pass distinct representatives from a full Aut
            # partition, rather than arbitrary epimorphisms with repeated kernels.
            partition = self.partition(d)
            identifiers = [partition.locate(row, self.order)[0] for row in rows]
            if len(set(identifiers)) != len(rows):
                raise ValueError("A5 factor coordinates repeat an automorphism orbit")
            proper = []
            for i in active:
                cert = self._image_certificate(rows[i])
                if len(cert["image_elements"]) == self.order:
                    epi.append(i)
                else:
                    if not cert["solvable"]:
                        raise ValueError("A5 proper image lacks a solvability certificate")
                    proper.append(i)
                    proper_certificates.append({"coordinate": i, **cert})
            active = proper
        action_degree = len(self.action[0])
        degree = action_degree*len(active)
        if degree > self.degree_limit:
            raise ValueError(f"finite-probe permutation degree exceeds {self.degree_limit}")
        perms = [Permutation([block*action_degree+self.action[rows[i][k]][x]
                              for block, i in enumerate(active) for x in range(action_degree)])
                 for k in range(d)] if active else []
        proper_order = int(PermutationGroup(perms).order()) if perms else 1
        result = {"order": self.order**len(epi)*proper_order,
                  "generators": vectors, "generator_alphabet": "compact-source",
                  "retained_coordinates": active, "permutation_degree": degree,
                  "algorithm": "A5-simple-proper-product" if self.kind == "A5" else "faithful-block-schreier-sims",
                  "order_certificate": {"simple_factor_count": len(epi),
                                        "epi_coordinates": epi, "proper_factor_order": proper_order,
                                        "proper_image_certificates": proper_certificates}}
        self._orders[rows] = result
        return result
