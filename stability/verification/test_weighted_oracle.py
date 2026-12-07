"""Independent mathematical checks; no primary solver or production result read."""

from copy import deepcopy
from functools import lru_cache
import random
import unittest

from weighted_oracle import BASIS, Mass, ZERO, hall_feasible, tiny_bottleneck2, verify_certificate


def mass(a=0, b=0, c=0):
    return {"prime_exponents": [a, b, c]}


def bar(birth, death, a=0, b=0, c=0):
    return {"birth": birth, "death": death, "multiplicity": mass(a, b, c)}


def split_certificate():
    total = mass(1, 1)
    return {"schema_version": 2, "basis": list(BASIS), "Q_order": 6, "distance2": 2,
        "clean_total": total, "clean_bars": [bar(2, 12, 1, 1)],
        "noisy_bars": [bar(1, 12, 1), bar(3, 12, 0, 1)], "candidate_count": 5,
        "matches": [{"clean_index": 0, "noisy_index": 0, "multiplicity": mass(1)},
                    {"clean_index": 0, "noisy_index": 1, "multiplicity": mass(0, 1)}],
        "clean_diagonal": [mass()], "noisy_diagonal": [mass(), mass()],
        "circulation": {"source_to_clean": [total], "noisy_to_sink": [mass(1), mass(0, 1)],
                        "sink_to_source": total},
        "previous_candidate2": 0,
        "previous_failure": {"kind": "lower_bound_cut", "epsilon2": 0, "vertices": ["C:0"],
                             "lower_entering": total, "upper_leaving": mass(), "deficit": total}}


class Arithmetic(unittest.TestCase):
    def test_all_small_mixed_vectors_against_integer_products(self):
        for a in range(-6, 7):
            for b in range(-6, 7):
                for c in range(-6, 7):
                    numerator = denominator = 1
                    for prime, exponent in zip(BASIS, (a, b, c)):
                        if exponent >= 0: numerator *= prime ** exponent
                        else: denominator *= prime ** -exponent
                    self.assertEqual(Mass((a, b, c)).sign(), (numerator > denominator) - (numerator < denominator))

    def test_rational_series_branch_against_manageable_exact_products(self):
        generator = random.Random(20261202)
        for _ in range(120):
            coefficients = (generator.randrange(1500, 4500), -generator.randrange(1000, 4000),
                            generator.randrange(-1000, 1000))
            numerator = denominator = 1
            for prime, exponent in zip(BASIS, coefficients):
                if exponent >= 0: numerator *= prime ** exponent
                else: denominator *= prime ** -exponent
            self.assertEqual(Mass(coefficients).sign(), (numerator > denominator) - (numerator < denominator))

    def test_astronomical_exponents_need_no_astronomical_power(self):
        # For N>=3, 2**N < 3**(N-1), since it holds at N=3 and 2/3<1.
        for power in (20, 30, 50, 100):
            n = 10 ** power
            self.assertEqual(Mass((n, 1 - n, 0)).sign(), -1)
            self.assertEqual(Mass((1 - n, n, 0)).sign(), 1)
            self.assertEqual(Mass((n, -n, 0)).sign(), -1)

    def test_addition_subtraction_and_irrational_positive_residue(self):
        two, three = Mass((1, 0, 0)), Mass((0, 1, 0))
        self.assertTrue(three - two > ZERO)
        self.assertEqual((three - two) + two, three)
        self.assertEqual(three - three, ZERO)


class HallMathematics(unittest.TestCase):
    def test_required_mass_splits_into_irrational_weights(self):
        clean, noisy = [bar(2, 12, 1, 1)], [bar(1, 12, 1), bar(3, 12, 0, 1)]
        self.assertFalse(hall_feasible(clean, noisy, 1))
        self.assertTrue(hall_feasible(clean, noisy, 2))
        self.assertEqual(tiny_bottleneck2(clean, noisy), 2)

    def test_unequal_irrational_mass_at_identical_support(self):
        clean, noisy = [bar(0, 10, 1)], [bar(0, 10, 0, 1)]
        self.assertFalse(hall_feasible(clean, noisy, 0))
        self.assertEqual(tiny_bottleneck2(clean, noisy), 10)
        self.assertEqual(tiny_bottleneck2(noisy, clean), 10)

    def test_both_directions_and_nontrivial_subsets_are_required(self):
        clean, noisy = [bar(0, 10, 1), bar(1, 10, 1)], [bar(0, 10, 1)]
        self.assertFalse(hall_feasible(clean, noisy, 2))
        self.assertFalse(hall_feasible(noisy, clean, 2))
        self.assertEqual(tiny_bottleneck2(clean, noisy), 9)

    def test_very_large_nearly_equal_masses_remain_unequal(self):
        n = 10 ** 30
        clean, noisy = [bar(0, 7, n)], [bar(0, 7, n - 1, 1)]
        self.assertFalse(hall_feasible(clean, noisy, 0))
        self.assertEqual(tiny_bottleneck2(clean, noisy), 7)

    def test_diagonal_cross_and_half_tick_boundaries(self):
        self.assertEqual(tiny_bottleneck2([], []), 0)
        self.assertFalse(hall_feasible([bar(0, 3, 0, 0, 1)], [], 2))
        self.assertTrue(hall_feasible([bar(0, 3, 0, 0, 1)], [], 3))
        self.assertEqual(tiny_bottleneck2([bar(0, 3, 0, 0, 1)], []), 3)
        self.assertEqual(tiny_bottleneck2([], [bar(0, 3, 0, 0, 1)]), 3)
        self.assertEqual(tiny_bottleneck2([bar(0, 2, 1)], [bar(100, 102, 0, 1)]), 2)

    def test_nongreedy_cross_matching(self):
        clean = [bar(2, 12, 1), bar(4, 12, 1)]
        noisy = [bar(3, 12, 1), bar(1, 12, 1)]
        self.assertEqual(tiny_bottleneck2(clean, noisy), 2)

    def test_duplicate_rows_and_zero_support_do_not_change_the_measure(self):
        duplicate = [bar(1, 9, 1), bar(1, 9, 0, 1)]
        merged = [bar(1, 9, 1, 1)]
        self.assertEqual(tiny_bottleneck2(duplicate, merged), 0)
        self.assertEqual(tiny_bottleneck2([bar(1, 1, 9), bar(0, 3)], []), 0)

    def test_negative_exponents_are_valid_when_total_log_mass_is_positive(self):
        a = [bar(0, 4, -1, 1)]
        b = [bar(0, 4, -1, 1)]
        self.assertEqual(tiny_bottleneck2(a, b), 0)

    def test_independent_integer_specialization_against_explicit_copy_search(self):
        # Copy expansion is used ONLY in this one-prime integer specialization;
        # it is not the oracle for general logarithmic real weights.
        generator = random.Random(9711)
        for _ in range(160):
            clean, noisy = [], []
            for side in (clean, noisy):
                for _ in range(generator.randrange(4)):
                    birth = generator.randrange(5)
                    side.append(bar(birth, birth + generator.randrange(1, 6), generator.randrange(1, 3)))
            left = [(row["birth"], row["death"]) for row in clean
                    for _ in range(row["multiplicity"]["prime_exponents"][0])]
            right = [(row["birth"], row["death"]) for row in noisy
                     for _ in range(row["multiplicity"]["prime_exponents"][0])]
            upper = max([0] + [d - b for b, d in left + right])
            expected = None
            for threshold in range(upper + 1):
                @lru_cache(maxsize=None)
                def search(position, used):
                    if position == len(left):
                        return all(used & (1 << j) or d - b <= threshold for j, (b, d) in enumerate(right))
                    birth, death = left[position]
                    if death - birth <= threshold and search(position + 1, used): return True
                    return any(not used & (1 << j)
                               and 2 * max(abs(birth - b), abs(death - d)) <= threshold
                               and search(position + 1, used | (1 << j))
                               for j, (b, d) in enumerate(right))
                if search(0, 0):
                    expected = threshold
                    break
            self.assertEqual(tiny_bottleneck2(clean, noisy), expected)


class Certificates(unittest.TestCase):
    def test_valid_split_witness_and_strict_predecessor_cut(self):
        self.assertEqual(verify_certificate(split_certificate())["threshold2"], 2)

    def test_valid_nested_result_interface(self):
        cert = split_certificate()
        result = {"basis": list(BASIS), "Q_order": 6, "threshold2": 2, "certificate": cert}
        self.assertEqual(verify_certificate(result)["threshold2"], 2)

    def test_oversized_noisy_mass_and_mixed_sign_diagonal_residue(self):
        cert = {"basis": list(BASIS), "Q_order": 6, "distance2": 10,
            "clean_bars": [bar(0, 10, 1)], "noisy_bars": [bar(0, 10, 0, 1)],
            "clean_total": mass(1), "candidate_count": 2,
            "matches": [{"clean_index": 0, "noisy_index": 0, "multiplicity": mass(1)}],
            "clean_diagonal": [mass()], "noisy_diagonal": [mass(-1, 1)],
            "circulation": {"source_to_clean": [mass(1)], "noisy_to_sink": [mass(1)], "sink_to_source": mass(1)},
            "previous_candidate2": 0, "previous_failure": {
                "kind": "mandatory_noise_exceeds_clean_total", "epsilon2": 0, "noisy_index": 0,
                "required": mass(0, 1), "clean_total": mass(1)}}
        self.assertEqual(verify_certificate(cert)["threshold2"], 10)

    def test_zero_threshold_and_zero_total_certificates(self):
        cert = {"basis": list(BASIS), "Q_order": 2, "distance2": 0, "clean_total": mass(),
            "clean_bars": [], "noisy_bars": [], "matches": [], "clean_diagonal": [], "noisy_diagonal": [],
            "circulation": {"source_to_clean": [], "noisy_to_sink": [], "sink_to_source": mass()},
            "candidate_count": 1, "previous_candidate2": None, "previous_failure": None}
        self.assertEqual(verify_certificate(cert)["threshold2"], 0)

    def test_tampered_fields_are_rejected_by_their_mathematical_constraints(self):
        mutators = [
            lambda c: c.update(clean_total=mass(2)),
            lambda c: c.update(distance2=1),
            lambda c: c.update(candidate_count=4),
            lambda c: c.update(previous_candidate2=1),
            lambda c: c.update(previous_failure=None),
            lambda c: c["previous_failure"].update(vertices=["alien"]),
            lambda c: c["previous_failure"].update(vertices=["C:0", "C:0"]),
            lambda c: c["previous_failure"].update(lower_entering=mass()),
            lambda c: c["previous_failure"].update(upper_leaving=mass(1, 1)),
            lambda c: c["previous_failure"].update(deficit=mass()),
            lambda c: c["matches"][0].update(multiplicity=mass(2)),
            lambda c: c["matches"][0].update(multiplicity=mass(-1)),
            lambda c: c["matches"][0].update(clean_index=True),
            lambda c: c["matches"][0].update(noisy_index=9),
            lambda c: c["matches"].append(deepcopy(c["matches"][0])),
            lambda c: c["matches"].pop(),
            lambda c: c.update(clean_diagonal=[mass(1)]),
            lambda c: c.update(noisy_diagonal=[]),
            lambda c: c["circulation"].update(sink_to_source=mass()),
            lambda c: c.update(basis=[2.0, 3, 5]),
            lambda c: c.update(Q_order=True),
        ]
        for mutation in mutators:
            cert = split_certificate()
            mutation(cert)
            with self.assertRaises(ValueError): verify_certificate(cert)

    def test_invalid_inputs_fail_closed(self):
        cases = [bar(0, -1, 1), bar(0, 3, -1), bar(0.0, 3, 1), bar(0, float("inf"), 1),
                 {"birth": 0, "death": 3, "multiplicity": {"prime_exponents": [True, 0, 0]}},
                 {"birth": 0, "death": 3, "multiplicity": {"prime_exponents": [1, 0]}}]
        for row in cases:
            with self.assertRaises(ValueError): tiny_bottleneck2([row], [])
        with self.assertRaises(ValueError): hall_feasible([], [], True)


if __name__ == "__main__":
    unittest.main()
