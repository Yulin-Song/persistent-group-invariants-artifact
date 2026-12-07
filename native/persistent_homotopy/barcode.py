"""Recover interval multiplicities from a finite one-parameter rank table."""

from .filtration import Scale


def intervals(scales: tuple[Scale, ...], ranks: list[list[int]]) -> list[dict]:
    """Each rank counts bars containing both endpoints, in either map direction."""
    count = len(scales)

    def rank(first: int, last: int) -> int:
        return ranks[first][last - first] if first >= 0 and last < count else 0

    bars = []
    for birth in range(count):
        for death in range(birth + 1, count + 1):
            # Subtract intervals that start earlier or continue farther.
            multiplicity = (rank(birth, death - 1) - rank(birth - 1, death - 1)
                            - rank(birth, death) + rank(birth - 1, death))
            if multiplicity < 0:
                raise RuntimeError("interval ranks do not define a persistence barcode")
            if multiplicity:
                bars.append({
                    "birth": scales[birth],
                    "death": scales[death] if death < count else None,
                    "multiplicity": multiplicity,
                })
    return bars
