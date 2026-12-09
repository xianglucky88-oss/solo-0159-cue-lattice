"""Map occurrence-state posteriors to vocabulary classes."""
from math import fsum


def by_class(states: tuple[int, ...], mass: tuple[float, ...], width: int) -> tuple[float, ...]:
    contributions: list[list[float]] = [[] for _ in range(width)]
    for label, value in zip(states, mass, strict=True):
        contributions[label].append(value)
    return tuple(fsum(values) for values in contributions)
