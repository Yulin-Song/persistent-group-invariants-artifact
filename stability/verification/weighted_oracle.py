"""Independent exact checks for finite-death logarithmically weighted barcodes.

No flow solver is imported or implemented here. Tiny feasibility is decided
by the two directional weighted Hall families. Larger witnesses are checked
by their transport equations and a strict lower-bound cut at the immediately
preceding endpoint/diagonal threshold.

Masses are a*ln(2)+b*ln(3)+c*ln(5). The common factor 1/ln(|Q|) cancels.
Large mixed-sign vectors are ordered using exact rational atanh-series bounds,
not floating-point logarithms or powers with enormous exponents.
"""

from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from math import gcd

BASIS = (2, 3, 5)
POWER_LIMIT = 2048


def _integer(value, label, *, nonnegative=False):
    if type(value) is not int or (nonnegative and value < 0):
        raise ValueError(label + " must be an exact" + (" nonnegative" if nonnegative else "") + " integer")
    return value


@lru_cache(maxsize=None)
def _log_bounds(prime, terms):
    """Proved bounds: partial atanh series <= ln(prime) <= partial+tail."""
    z = Fraction(prime - 1, prime + 1)
    square = z * z
    power = z
    partial = Fraction(0)
    for k in range(terms):
        partial += 2 * power / (2 * k + 1)
        power *= square
    tail = 2 * power / ((2 * terms + 1) * (1 - square))
    return partial, partial + tail


@lru_cache(maxsize=65536)
def _sign(coefficients):
    if all(value == 0 for value in coefficients):
        return 0
    if all(value >= 0 for value in coefficients):
        return 1
    if all(value <= 0 for value in coefficients):
        return -1
    common = 0
    for value in coefficients:
        common = gcd(common, abs(value))
    reduced = tuple(value // common for value in coefficients)
    if sum(abs(value) for value in reduced) <= POWER_LIMIT:
        numerator = denominator = 1
        for prime, exponent in zip(BASIS, reduced):
            if exponent >= 0:
                numerator *= prime ** exponent
            else:
                denominator *= prime ** -exponent
        return (numerator > denominator) - (numerator < denominator)
    terms = 32
    while True:
        lower = upper = Fraction(0)
        for prime, exponent in zip(BASIS, reduced):
            left, right = _log_bounds(prime, terms)
            if exponent >= 0:
                lower += exponent * left
                upper += exponent * right
            else:
                lower += exponent * right
                upper += exponent * left
        if lower > 0:
            return 1
        if upper < 0:
            return -1
        # Unique factorization implies a nonzero integer prime vector cannot
        # have zero logarithm. The rigorously shrinking bounds must separate.
        terms *= 2


@dataclass(frozen=True)
class Mass:
    exponents: tuple

    def __post_init__(self):
        if len(self.exponents) != 3 or any(type(value) is not int for value in self.exponents):
            raise ValueError("mass requires three exact integer prime exponents")

    @classmethod
    def parse(cls, value):
        if isinstance(value, cls):
            return value
        if isinstance(value, dict) and set(value) == {"prime_exponents"}:
            value = value["prime_exponents"]
        if not isinstance(value, (list, tuple)):
            raise ValueError("mass must be a prime_exponents vector")
        return cls(tuple(value))

    def sign(self):
        return _sign(self.exponents)

    def __add__(self, other):
        other = Mass.parse(other)
        return Mass(tuple(a + b for a, b in zip(self.exponents, other.exponents)))

    def __sub__(self, other):
        other = Mass.parse(other)
        return Mass(tuple(a - b for a, b in zip(self.exponents, other.exponents)))

    def __lt__(self, other):
        return (self - other).sign() < 0

    def __le__(self, other):
        return (self - other).sign() <= 0

    def document(self):
        return {"prime_exponents": list(self.exponents)}


ZERO = Mass((0, 0, 0))


def _sum(values):
    result = ZERO
    for value in values:
        result = result + value
    return result


def _bars(values, *, merge):
    if not isinstance(values, (list, tuple)):
        raise ValueError("bars must be a finite list")
    parsed = []
    for row in values:
        if not isinstance(row, dict) or not {"birth", "death", "multiplicity"} <= set(row):
            raise ValueError("each bar needs birth, death and multiplicity")
        birth = _integer(row["birth"], "birth")
        death = _integer(row["death"], "death")
        amount = Mass.parse(row["multiplicity"])
        if death < birth or amount.sign() < 0:
            raise ValueError("negative interval length or mass")
        if death == birth or amount == ZERO:
            if not merge:
                raise ValueError("certificate support contains a zero-length or zero-mass row")
            continue
        parsed.append((birth, death, amount))
    if not merge:
        return parsed
    counts = {}
    for birth, death, amount in parsed:
        counts[birth, death] = counts.get((birth, death), ZERO) + amount
    return [(birth, death, counts[birth, death]) for birth, death in sorted(counts)]


def _cost(left, right):
    return 2 * max(abs(left[0] - right[0]), abs(left[1] - right[1]))


def _candidates(clean, noisy):
    return sorted({0, *(death - birth for birth, death, _ in clean),
                   *(death - birth for birth, death, _ in noisy),
                   *(_cost(left, right) for left in clean for right in noisy)})


def candidate_thresholds2(clean_bars, noisy_bars):
    return _candidates(_bars(clean_bars, merge=True), _bars(noisy_bars, merge=True))


def _hall(clean, noisy, threshold2, max_required):
    long_indices = [i for i, (birth, death, _) in enumerate(clean) if death - birth > threshold2]
    if len(long_indices) > max_required:
        raise ValueError("tiny Hall oracle required-support bound exceeded")
    neighborhoods = {i: {j for j, right in enumerate(noisy) if _cost(clean[i], right) <= threshold2}
                     for i in long_indices}
    # Every optional short row can be omitted from a worst Hall subset:
    # including it adds no required mass and only enlarges its neighborhood.
    for mask in range(1, 1 << len(long_indices)):
        subset = [i for bit, i in enumerate(long_indices) if mask & (1 << bit)]
        neighbors = set().union(*(neighborhoods[i] for i in subset))
        required = _sum(clean[i][2] for i in subset)
        available = _sum(noisy[j][2] for j in neighbors)
        if required > available:
            return False
    return True


def hall_feasible(clean_bars, noisy_bars, threshold2, *, max_required=18):
    """Exact real-mass tiny oracle via Hall subsets, with no network flow."""
    threshold2 = _integer(threshold2, "threshold2", nonnegative=True)
    max_required = _integer(max_required, "max_required", nonnegative=True)
    clean, noisy = _bars(clean_bars, merge=True), _bars(noisy_bars, merge=True)
    return (_hall(clean, noisy, threshold2, max_required)
            and _hall(noisy, clean, threshold2, max_required))


def tiny_bottleneck2(clean_bars, noisy_bars, *, max_required=18):
    """Smallest exact doubled-tick threshold under weighted Hall feasibility."""
    for threshold in candidate_thresholds2(clean_bars, noisy_bars):
        if hall_feasible(clean_bars, noisy_bars, threshold, max_required=max_required):
            return threshold
    raise AssertionError("all finite bars must eventually admit diagonal transport")


def _mass_list(values, length, label):
    if not isinstance(values, list) or len(values) != length:
        raise ValueError(label + " has wrong shape")
    result = [Mass.parse(value) for value in values]
    if any(value.sign() < 0 for value in result):
        raise ValueError(label + " contains negative mass")
    return result


def _failure(clean, noisy, total, threshold, failure):
    if not isinstance(failure, dict) or _integer(failure.get("epsilon2"), "failure epsilon2", nonnegative=True) != threshold:
        raise ValueError("missing or wrong predecessor failure")
    if failure.get("kind") == "mandatory_noise_exceeds_clean_total":
        j = _integer(failure.get("noisy_index"), "noisy_index", nonnegative=True)
        if (j >= len(noisy) or noisy[j][1] - noisy[j][0] <= threshold or noisy[j][2] <= total
                or Mass.parse(failure.get("required")) != noisy[j][2]
                or Mass.parse(failure.get("clean_total")) != total):
            raise ValueError("oversized mandatory-noise witness is false")
        return
    if failure.get("kind") != "lower_bound_cut":
        raise ValueError("unknown predecessor witness")
    vertices = failure.get("vertices")
    labels = {"S", "T", *[f"C:{i}" for i in range(len(clean))], *[f"N:{j}" for j in range(len(noisy))]}
    if (not isinstance(vertices, list) or any(not isinstance(value, str) for value in vertices)
            or len(set(vertices)) != len(vertices) or not set(vertices) <= labels):
        raise ValueError("invalid cut vertex list")
    cut = set(vertices)
    if any(death - birth > threshold and amount > total for birth, death, amount in noisy):
        raise ValueError("cut uses a network with a lower bound exceeding its upper bound")
    entering = leaving = ZERO
    # Reconstruct only the cut sums directly, not the primary solver's graph.
    for i, (birth, death, amount) in enumerate(clean):
        inside = f"C:{i}" in cut
        if "S" not in cut and inside and death - birth > threshold:
            entering = entering + amount
        if "S" in cut and not inside:
            leaving = leaving + amount
        if inside:
            for j, right in enumerate(noisy):
                if f"N:{j}" not in cut and _cost(clean[i], right) <= threshold:
                    leaving = leaving + total
    for j, (birth, death, amount) in enumerate(noisy):
        inside = f"N:{j}" in cut
        if not inside and "T" in cut and death - birth > threshold:
            entering = entering + amount
        if inside and "T" not in cut:
            leaving = leaving + (amount if amount <= total else total)
    if "T" in cut and "S" not in cut:
        leaving = leaving + total
    if (entering <= leaving or Mass.parse(failure.get("lower_entering")) != entering
            or Mass.parse(failure.get("upper_leaving")) != leaving
            or Mass.parse(failure.get("deficit")) != entering - leaving):
        raise ValueError("cut does not prove predecessor infeasibility")
    if "required_superflow" in failure or "achieved_superflow" in failure:
        required = Mass.parse(failure.get("required_superflow"))
        achieved = Mass.parse(failure.get("achieved_superflow"))
        if achieved.sign() < 0 or required <= achieved or required - achieved != entering - leaving:
            raise ValueError("superflow statistics disagree with the strict cut")


def verify_certificate(record):
    """Check a primary result/certificate using only exact transport arithmetic.

    Either pass a certificate with basis/Q_order fields, or a result object
    carrying those fields and a nested ``certificate``. A returned PASS proves
    the supplied finite barcodes' bottleneck value, not their derivation from
    the original rank tables; that binding requires a separate input audit.
    """
    if (not isinstance(record, dict) or record.get("basis") != list(BASIS)
            or any(type(value) is not int for value in record.get("basis", []))):
        raise ValueError("record must declare prime basis [2,3,5]")
    q_order = _integer(record.get("Q_order"), "Q_order", nonnegative=True)
    if q_order <= 1:
        raise ValueError("Q_order must exceed one")
    certificate = record.get("certificate", record)
    if not isinstance(certificate, dict):
        raise ValueError("certificate must be an object")
    threshold = record.get("threshold2", certificate.get("distance2"))
    threshold = _integer(threshold, "threshold2", nonnegative=True)
    if "distance2" in certificate and _integer(certificate["distance2"], "distance2", nonnegative=True) != threshold:
        raise ValueError("distance2 and threshold2 differ")
    if "threshold2" in certificate and _integer(certificate["threshold2"], "nested threshold2", nonnegative=True) != threshold:
        raise ValueError("nested threshold2 differs")
    clean = _bars(certificate.get("clean_bars"), merge=False)
    noisy = _bars(certificate.get("noisy_bars"), merge=False)
    total = _sum(row[2] for row in clean)
    if Mass.parse(certificate.get("clean_total")) != total:
        raise ValueError("clean total does not equal the full supplied mass")
    rows = [ZERO for _ in clean]
    columns = [ZERO for _ in noisy]
    seen = set()
    matches = certificate.get("matches")
    if not isinstance(matches, list):
        raise ValueError("matches must be a list")
    for match in matches:
        if not isinstance(match, dict):
            raise ValueError("match must be an object")
        i = _integer(match.get("clean_index"), "clean_index", nonnegative=True)
        j = _integer(match.get("noisy_index"), "noisy_index", nonnegative=True)
        amount = Mass.parse(match.get("multiplicity"))
        if (i >= len(clean) or j >= len(noisy) or (i, j) in seen or amount.sign() <= 0
                or _cost(clean[i], noisy[j]) > threshold):
            raise ValueError("invalid or inadmissible positive transport entry")
        seen.add((i, j))
        rows[i] = rows[i] + amount
        columns[j] = columns[j] + amount
    residuals = ([bar[2] - rows[i] for i, bar in enumerate(clean)],
                 [bar[2] - columns[j] for j, bar in enumerate(noisy)])
    for bars, residual in zip((clean, noisy), residuals):
        if any(value.sign() < 0 or (value != ZERO and death - birth > threshold)
               for (birth, death, _), value in zip(bars, residual)):
            raise ValueError("capacity exceeded or long mass left on the diagonal")
    if (_mass_list(certificate.get("clean_diagonal"), len(clean), "clean diagonal") != residuals[0]
            or _mass_list(certificate.get("noisy_diagonal"), len(noisy), "noisy diagonal") != residuals[1]):
        raise ValueError("diagonal residues disagree with the transport")
    circulation = certificate.get("circulation")
    if not isinstance(circulation, dict):
        raise ValueError("circulation must be an object")
    if (_mass_list(circulation.get("source_to_clean"), len(clean), "source rows") != rows
            or _mass_list(circulation.get("noisy_to_sink"), len(noisy), "sink columns") != columns
            or Mass.parse(circulation.get("sink_to_source")) != _sum(rows)):
        raise ValueError("circulation metadata disagrees with transport counts")
    candidates = _candidates(clean, noisy)
    if threshold not in candidates or _integer(certificate.get("candidate_count"), "candidate_count", nonnegative=True) != len(candidates):
        raise ValueError("winner or candidate count differs from exact geometry")
    index = candidates.index(threshold)
    previous = candidates[index - 1] if index else None
    supplied_previous = certificate.get("previous_candidate2")
    if supplied_previous != previous or (previous is not None and type(supplied_previous) is not int):
        raise ValueError("predecessor threshold differs")
    if previous is None:
        if certificate.get("previous_failure") is not None:
            raise ValueError("zero threshold cannot have a predecessor")
    else:
        _failure(clean, noisy, total, previous, certificate.get("previous_failure"))
    return {"status": "INDEPENDENT_EXACT_WEIGHTED_CERTIFICATE_PASS", "threshold2": threshold,
            "Q_order": q_order, "basis": list(BASIS), "positive_transport_entries": len(matches),
            "clean_support": len(clean), "noisy_support": len(noisy),
            "method": "direct transport equations plus strict predecessor cut; no primary solver imports"}
