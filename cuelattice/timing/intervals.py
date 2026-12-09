"""Enumerate possible half-open residence intervals under a separate output cap."""
from bisect import bisect_left
from dataclasses import dataclass
from itertools import groupby
from math import exp, fsum

from ..errors import BudgetExceeded
from ..logarithms import ZERO
from .boundaries import Boundary


@dataclass(frozen=True, slots=True)
class Interval:
    start: int
    stop: int
    log_probability: float

    @property
    def probability(self) -> float:
        return exp(self.log_probability)


def residence_prefix(run: tuple[Boundary, ...]) -> tuple[tuple[float, float], ...]:
    # Preserve the rounding residual so short, late intervals survive subtraction.
    total = correction = 0.0
    prefix = [(total, correction)]
    for point in run:
        value = point.residence
        updated = total + value
        residual = ((total - updated) + value if abs(total) >= abs(value)
                    else (value - updated) + total)
        correction += residual
        total = updated
        prefix.append((total, correction))
    return tuple(prefix)


def assemble_intervals(points: tuple[Boundary, ...], log_mass: float, limit: int) -> tuple[Interval, ...]:
    intervals = []
    for _, group in groupby(enumerate(points), key=lambda pair: pair[1].frame - pair[0]):
        run = tuple(point for _, point in group)
        ends = tuple(index for index, point in enumerate(run) if point.exit != ZERO)
        cumulative = residence_prefix(run)
        for start, first in enumerate(run):
            if first.entry == ZERO:
                continue
            offset = bisect_left(ends, start)
            if len(intervals) + len(ends) - offset > limit:
                raise BudgetExceeded(f"timing distribution exceeds {limit} intervals")
            for index in range(offset, len(ends)):
                last = ends[index]
                before, before_residual = cumulative[start]
                after, after_residual = cumulative[last + 1]
                relative = fsum((first.entry, after, after_residual, -before, -before_residual,
                                 run[last].exit, -log_mass))
                intervals.append(Interval(first.frame, run[last].frame + 1, min(0.0, relative)))
    return tuple(intervals)
