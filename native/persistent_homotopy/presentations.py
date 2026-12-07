"""Bounded Tietze eliminations with explicit substitutions for old letters."""

from collections import Counter, defaultdict, deque
from collections.abc import Iterable
from dataclasses import dataclass

from .pi1 import Word


@dataclass
class _Visits:
    remaining: int

    def spend(self, count: int) -> None:
        if count > self.remaining:
            raise ValueError("presentation substitution visit limit exceeded")
        self.remaining -= count


def _inverse(word: Word) -> Word:
    return tuple(-letter for letter in reversed(word))


def _rewrite(words: Iterable[Word], images: tuple[Word, ...], visits: _Visits) -> tuple[Word, ...]:
    result = []
    for word in words:
        reduced: list[int] = []
        for letter in word:
            replacement = images[abs(letter) - 1]
            visits.spend(len(replacement))
            letters = replacement if letter > 0 else (-x for x in reversed(replacement))
            for value in letters:
                if reduced and reduced[-1] == -value:
                    reduced.pop()
                else:
                    reduced.append(value)
        result.append(tuple(reduced))
    return tuple(result)


def substitute(words: Iterable[Word], images: tuple[Word, ...], max_visits: int) -> tuple[Word, ...]:
    """Rewrite signed words, with a budget charged before each substitution."""
    return _rewrite(words, images, _Visits(max_visits))


def _unit_position(word: Word) -> int | None:
    occurrences = Counter(abs(letter) for letter in word)
    return next((index for index, letter in enumerate(word)
                 if occurrences[abs(letter)] == 1), None)


@dataclass(frozen=True)
class SimplifiedPresentation:
    retained: tuple[int, ...]
    relators: tuple[Word, ...]
    original_images: tuple[Word, ...]
    remaining_visits: int


def simplify(generators: int, relators: tuple[Word, ...], *, max_visits: int,
             max_letters: int) -> SimplifiedPresentation:
    """Remove unit generators and record their words in the remaining basis."""
    originals = tuple((letter,) for letter in range(1, generators + 1))
    retained = set(range(1, generators + 1))
    current = relators
    visits = _Visits(max_visits)
    while True:
        for index, relator in enumerate(current):
            position = _unit_position(relator)
            if position is not None:
                break
        else:
            break

        letter = relator[position]
        generator = abs(letter)
        # In u*x^e*v=1 the generator occurs once counting both signs, so
        # the word (u^-1*v^-1)^e contains neither x nor its inverse.
        word = _inverse(relator[:position]) + _inverse(relator[position + 1:])
        replacement = word if letter > 0 else _inverse(word)
        images = tuple(replacement if i == generator else (i,) for i in range(1, generators + 1))
        remaining_relators = current[:index] + current[index + 1:]
        current = tuple(word for word in _rewrite(remaining_relators, images, visits) if word)
        originals = _rewrite(originals, images, visits)
        if sum(map(len, current)) + sum(map(len, originals)) > max_letters:
            raise ValueError("intermediate presentation exceeds the letter limit")
        retained.remove(generator)

    ordered = tuple(sorted(retained))
    compact = {original: i for i, original in enumerate(ordered, 1)}
    reindex = tuple((compact[i],) if i in compact else () for i in range(1, generators + 1))
    return SimplifiedPresentation(ordered, _rewrite(current, reindex, visits),
                                  _rewrite(originals, reindex, visits), visits.remaining)


def bounded_presentation(generators: int, relators: tuple[Word, ...]) -> SimplifiedPresentation:
    """Shared presentation boundary for the finite representation probes."""
    if generators > 32 or len(relators) > 64:
        raise ValueError("presentation exceeds 32 raw generators or 64 relators")
    if sum(map(len, relators)) > 10_000:
        raise ValueError("presentation exceeds 10,000 relator letters")
    working = simplify(generators, relators, max_visits=1_000_000, max_letters=10_000)
    if len(working.retained) > 12:
        raise ValueError("presentation exceeds 12 retained generators")
    return working


def trivial_by_unit_relators(generators: int, relators: tuple[Word, ...]) -> bool:
    """Prove every generator is trivial by successively deleting known letters."""
    known = set()
    affected = defaultdict(list)
    remaining = [Counter(abs(letter) for letter in relator) for relator in relators]
    for i, counts in enumerate(remaining):
        for letter in counts:
            affected[letter].append(i)
    ready = deque(i for i, counts in enumerate(remaining) if len(counts) == 1)
    while ready:
        counts = remaining[ready.popleft()]
        if len(counts) != 1:
            continue
        (letter, occurrences), = counts.items()
        if occurrences != 1 or letter in known:
            continue
        # Every other letter in the relator is already the identity.
        known.add(letter)
        for i in affected[letter]:
            del remaining[i][letter]
            if len(remaining[i]) == 1:
                ready.append(i)
    return len(known) == generators
