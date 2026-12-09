"""Forward messages and a rolling reverse pass over packed state IDs."""
from collections.abc import Iterator
from dataclasses import dataclass

from ..logarithms import ZERO, logsumexp
from ..normalization import log_softmax
from .prepared import Prepared


@dataclass(frozen=True, slots=True)
class ForwardTrace:
    prefixes: tuple[dict[int, float], ...]
    log_mass: float


def forward_trace(prepared: Prepared) -> ForwardTrace:
    graph = prepared.geometry.graph
    rows = []
    previous = dict.fromkeys(graph.starts, 0.0)
    for frame, (states, scores) in enumerate(zip(prepared.geometry.rows, prepared.sample.scores, strict=True)):
        emissions = log_softmax(scores)
        current = {}
        for state in states:
            incoming = previous[state] if not frame else logsumexp(
                previous[origin] for origin in graph.predecessors[state] if origin in previous)
            current[state] = incoming + emissions[graph.classes[state]]
        rows.append(current)
        previous = current
    mass = logsumexp(previous.get(end, ZERO) for end in graph.ends) if rows else 0.0
    return ForwardTrace(tuple(rows), mass)


def reverse_messages(prepared: Prepared) -> Iterator[tuple[int, dict[int, float], tuple[float, ...]]]:
    graph = prepared.geometry.graph
    state_rows = prepared.geometry.rows
    # At the final frame all surviving states are accepting.
    weighted_next = dict.fromkeys(graph.ends, 0.0)
    for frame in reversed(range(len(state_rows))):
        states = state_rows[frame]
        emissions = log_softmax(prepared.sample.scores[frame])
        if frame == len(state_rows) - 1:
            suffix = dict.fromkeys(states, 0.0)
        else:
            suffix = {state: logsumexp(weighted_next[end] for end in graph.successors[state]
                                      if end in weighted_next) for state in states}
        yield frame, suffix, emissions
        weighted_next = {state: suffix[state] + emissions[graph.classes[state]] for state in states}
