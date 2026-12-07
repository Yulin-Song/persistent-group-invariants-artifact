"""Exact weighted bottleneck for mu_Q, with splittable logarithmic mass.

Mass vectors are natural-log linear forms in (2,3,5). The common positive
factor 1/log(|Q|) cancels within a comparison. No weights are rounded,
capped, expanded into copies, or constrained to preserve prime components.
"""
from decimal import Decimal, localcontext
from functools import lru_cache, total_ordering
from pathlib import Path
import hashlib
import importlib.util
import math

BASIS = (2, 3, 5)
STATS = {"decimal_comparisons": 0, "max_decimal_digits": 0}
FLOW_SOURCE = Path(__file__).resolve().parent / "_flow_core.py"
spec = importlib.util.spec_from_file_location("accepted_capacitated_flow", FLOW_SOURCE)
native = importlib.util.module_from_spec(spec)
spec.loader.exec_module(native)
FLOW_SHA256 = hashlib.sha256(FLOW_SOURCE.read_bytes()).hexdigest()


@lru_cache(maxsize=None)
def log_bounds(digits):
    """Return rigorous scaled integer bounds; Decimal.ln is correctly rounded."""
    unit = 10 ** digits
    bounds = []
    with localcontext() as ctx:
        ctx.prec = digits + 12
        for p in BASIS:
            value = Decimal(p).ln()
            # ln(p)<2. Rounding error at this precision is <10^(-digits-10).
            numerator, denominator = value.as_integer_ratio()
            floor = numerator * unit // denominator
            bounds.append((floor - 1, floor + 2))
    return tuple(bounds)


@lru_cache(maxsize=200000)
def log_sign(vector):
    if not any(vector):
        return 0
    if all(e >= 0 for e in vector):
        return 1
    if all(e <= 0 for e in vector):
        return -1
    divisor = math.gcd(*vector)
    if divisor > 1:
        return log_sign(tuple(e // divisor for e in vector))
    if sum(abs(e) for e in vector) <= 10000:
        left = math.prod(p ** e for p, e in zip(BASIS, vector) if e > 0)
        right = math.prod(p ** -e for p, e in zip(BASIS, vector) if e < 0)
        return (left > right) - (left < right)
    digits = 64
    while digits <= 8192:
        bounds = log_bounds(digits)
        lower = sum(e * (lo if e >= 0 else hi)
                    for e, (lo, hi) in zip(vector, bounds))
        upper = sum(e * (hi if e >= 0 else lo)
                    for e, (lo, hi) in zip(vector, bounds))
        STATS["decimal_comparisons"] += 1
        STATS["max_decimal_digits"] = max(STATS["max_decimal_digits"], digits)
        if lower > 0:
            return 1
        if upper < 0:
            return -1
        digits *= 2
    raise ArithmeticError("Logarithmic comparison remains uncertified")


@total_ordering
class LogMass:
    __slots__ = ("v",)

    def __init__(self, vector=(0, 0, 0)):
        self.v = tuple(vector)
        if len(self.v) != 3 or any(type(e) is not int for e in self.v):
            raise ValueError("Mass needs three exact integer exponents")

    @staticmethod
    def coerce(value):
        if isinstance(value, LogMass):
            return value
        if type(value) is int and value == 0:
            return LogMass()
        raise TypeError("Only logarithmic mass or scalar zero is allowed")

    def __add__(self, other):
        other = self.coerce(other)
        return LogMass(tuple(a + b for a, b in zip(self.v, other.v)))

    __radd__ = __add__

    def __neg__(self):
        return LogMass(tuple(-e for e in self.v))

    def __sub__(self, other):
        return self + (-self.coerce(other))

    def __rsub__(self, other):
        return self.coerce(other) + (-self)

    def __eq__(self, other):
        try:
            return self.v == self.coerce(other).v
        except TypeError:
            return False

    def __lt__(self, other):
        other = self.coerce(other)
        return log_sign(tuple(a - b for a, b in zip(self.v, other.v))) < 0

    def __bool__(self):
        return any(self.v)

    def __repr__(self):
        return "LogMass" + repr(self.v)


def normalise(bars):
    counts = {}
    for bar in bars:
        birth, death = bar["birth"], bar["death"]
        if type(birth) is not int or type(death) is not int or death < birth:
            raise ValueError("Finite exact integer endpoints are required")
        value = bar["multiplicity"]
        if isinstance(value, dict):
            value = value["prime_exponents"]
        mass = value if isinstance(value, LogMass) else LogMass(value)
        if mass < 0:
            raise ValueError("Negative input mass")
        if mass and death > birth:
            counts[birth, death] = counts.get((birth, death), LogMass()) + mass
    return [{"birth": b, "death": d, "multiplicity": mass}
            for (b, d), mass in sorted(counts.items())]


def encode(value):
    if isinstance(value, LogMass):
        return {"prime_exponents": list(value.v)}
    if isinstance(value, dict):
        return {k: encode(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [encode(v) for v in value]
    return value


def weighted_bottleneck(clean_bars, noisy_bars):
    clean, noisy = normalise(clean_bars), normalise(noisy_bars)
    total = sum((b["multiplicity"] for b in clean), LogMass())
    candidates = native._candidates(clean, noisy)
    low, high = 0, len(candidates) - 1
    while low < high:
        mid = (low + high) // 2
        possible, _ = native._feasible(clean, noisy, total, candidates[mid])
        if possible:
            high = mid
        else:
            low = mid + 1
    index, winner = low, candidates[low]
    possible, matching = native._feasible(clean, noisy, total, winner)
    if not possible:
        raise ArithmeticError("Maximum finite candidate must be feasible")
    previous = None
    if index:
        feasible_before, previous = native._feasible(
            clean, noisy, total, candidates[index - 1])
        if feasible_before:
            raise ArithmeticError("Winning threshold is not minimal")
    certificate = {
        "schema_version": 2, "object": "weighted_mu_Q",
        "prime_basis": list(BASIS), "distance2": winner,
        "clean_total": total, "clean_bars": clean, "noisy_bars": noisy,
        "candidate_count": len(candidates),
        "previous_candidate2": candidates[index - 1] if index else None,
        "previous_failure": previous, **matching,
        "units": "distance2 / 2 original physical distance ticks",
        "weights": "exact logarithmic capacities, no truncation",
    }
    return winner, encode(certificate)
