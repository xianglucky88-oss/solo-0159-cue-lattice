"""Collapse runs before removing blanks, without depending on lattice topology."""
from itertools import groupby


def collapse(labels: tuple[int, ...], blank: int) -> tuple[int, ...]:
    return tuple(label for label, _ in groupby(labels) if label != blank)
