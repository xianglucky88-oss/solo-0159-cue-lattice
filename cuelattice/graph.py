"""Compile CTC transitions into occurrence-specific states."""
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class Graph:
    classes: tuple[int, ...]
    predecessors: tuple[tuple[int, ...], ...]
    successors: tuple[tuple[int, ...], ...]
    starts: tuple[int, ...]
    ends: tuple[int, ...]


def build_graph(target: tuple[int, ...], blank: int) -> Graph:
    classes = [blank]
    for label in target:
        classes.extend((label, blank))
    successors = [[] for _ in classes]
    predecessors = []
    for state, label in enumerate(classes):
        legal = [state]
        if state:
            legal.append(state - 1)
        if state >= 2 and label != blank and label != classes[state - 2]:
            legal.append(state - 2)
        previous = tuple(sorted(legal))
        predecessors.append(previous)
        for origin in previous:
            successors[origin].append(state)
    count = len(classes)
    starts = (0, 1) if target else (0,)
    ends = (count - 2, count - 1) if target else (0,)
    return Graph(tuple(classes), tuple(predecessors), tuple(map(tuple, successors)), starts, ends)
