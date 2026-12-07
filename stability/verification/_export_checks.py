"""Original independent audit helpers, extracted without changing definitions."""
from copy import deepcopy
from weighted_oracle import BASIS, Mass


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def zero_adapter(certificate):
    """Convert only scalar integer zero in declared mass fields; preserve value."""
    mass_fields = {"clean_total", "multiplicity", "lower_entering", "upper_leaving", "deficit",
                   "required_superflow", "achieved_superflow", "required", "sink_to_source"}
    mass_lists = {"clean_diagonal", "noisy_diagonal", "source_to_clean", "noisy_to_sink"}

    def convert_mass(value):
        if type(value) is int and value == 0:
            return {"prime_exponents": [0, 0, 0]}
        Mass.parse(value)
        return value

    def recurse(value):
        if isinstance(value, dict):
            return {key: (convert_mass(item) if key in mass_fields else
                          [convert_mass(element) for element in item] if key in mass_lists else recurse(item))
                    for key, item in value.items()}
        if isinstance(value, list):
            return [recurse(item) for item in value]
        return value

    return recurse(deepcopy(certificate))


def document(birth, death, vector):
    return {"birth": birth, "death": death, "multiplicity": {"prime_exponents": list(vector)}}


def canonical_export_bars(bars):
    counts = {}
    for row in bars:
        key = row["birth_ticks"], row["death_ticks"]
        require(all(type(value) is int for value in key) and key[0] < key[1], "invalid exported finite endpoints")
        value = Mass.parse(row["weight_vector"])
        require(value.sign() > 0, "zero/negative exported support mass")
        counts[key] = counts.get(key, Mass((0, 0, 0))) + value
    return [document(birth, death, counts[birth, death].exponents) for birth, death in sorted(counts)]
