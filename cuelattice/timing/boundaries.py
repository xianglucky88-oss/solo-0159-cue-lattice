"""Factor a position's complete paths into entry, residence and exit weights."""
from dataclasses import dataclass

from ..logarithms import ZERO, logsumexp
from ..packed.messages import ForwardTrace, reverse_messages
from ..packed.prepared import Prepared


@dataclass(frozen=True, slots=True)
class Boundary:
    frame: int
    entry: float
    residence: float
    exit: float


def boundaries(prepared: Prepared, trace: ForwardTrace, state: int) -> tuple[Boundary, ...]:
    graph = prepared.geometry.graph
    origins = tuple(origin for origin in graph.predecessors[state] if origin != state)
    destinations = tuple(end for end in graph.successors[state] if end != state)
    target_class = graph.classes[state]
    next_exits = ()
    points = []
    for frame, suffix, emissions in reverse_messages(prepared):
        if state in suffix:
            if frame:
                prior = trace.prefixes[frame - 1]
                entry = logsumexp(prior.get(origin, ZERO) for origin in origins)
            else:
                entry = 0.0 if state in graph.starts else ZERO
            if frame == len(prepared.geometry.rows) - 1:
                exit_weight = 0.0 if state in graph.ends else ZERO
            else:
                exit_weight = logsumexp(next_exits)
            points.append(Boundary(frame, entry, emissions[target_class], exit_weight))
        next_exits = tuple(suffix[end] + emissions[graph.classes[end]] for end in destinations if end in suffix)
    return tuple(reversed(points))
