"""Translate best-path states into occurrence intervals."""
from dataclasses import dataclass
from itertools import groupby


@dataclass(frozen=True, slots=True)
class Segment:
    position: int
    label: int
    start: int
    stop: int


def segments(path: tuple[int, ...], classes: tuple[int, ...]) -> tuple[Segment, ...]:
    bounds = []
    frame = 0
    for state, run in groupby(path):
        stop = frame + sum(1 for _ in run)
        if state % 2:
            bounds.append(Segment(state // 2, classes[state], frame, stop))
        frame = stop
    return tuple(bounds)
