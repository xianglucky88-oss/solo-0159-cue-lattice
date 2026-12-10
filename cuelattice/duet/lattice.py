"""Dense log-domain lattice for one clocked worker end.

The graph is the same occurrence-specific CTC graph used by the core library;
frame emissions are log-softmaxed raw logits and time windows become per-frame
state masks through each frame's left nanosecond endpoint.
"""
from dataclasses import dataclass

from ..errors import NoAlignment
from ..graph import Graph, build_graph
from ..logarithms import ZERO, logsumexp
from ..normalization import log_softmax
from .clock import frame_allowed_by_time
from .end import WorkerEnd


@dataclass(frozen=True, slots=True)
class Lattice:
    end: WorkerEnd
    graph: Graph
    weights: tuple[tuple[float, ...], ...]  # weights[frame][state] = log emission or -inf

    @property
    def frames(self) -> int:
        return self.end.frames

    @property
    def states(self) -> int:
        return len(self.graph.classes)


def build_lattice(end: WorkerEnd) -> Lattice:
    graph = build_graph(end.target, end.vocabulary.blank)
    rows = []
    for frame, row in enumerate(end.valid_scores):
        emissions = log_softmax(row)  # validates finiteness and score range
        left_ns = end.left_ns[frame]
        weights = tuple(
            emissions[graph.classes[state]]
            if frame_allowed_by_time(state, left_ns, end.window_index)
            else ZERO
            for state in range(len(graph.classes))
        )
        rows.append(weights)
    return Lattice(end, graph, tuple(rows))


def check_feasible(lattice: Lattice) -> None:
    """Active-set structural feasibility under the nanosecond windows."""
    graph = lattice.graph
    frames = lattice.frames
    if frames == 0:
        raise NoAlignment("no valid frames for the two annotated positions")
    active = set(graph.starts)
    for frame in range(frames):
        if frame:
            active = {end_state for state in active
                      for end_state in graph.successors[state]}
        active = {state for state in active if lattice.weights[frame][state] != ZERO}
        if not active:
            raise NoAlignment("the nanosecond constraint windows admit no complete CTC path")
    if active.isdisjoint(graph.ends):
        raise NoAlignment("the nanosecond constraint windows admit no complete CTC path")


def forward_table(lattice: Lattice) -> tuple[tuple[tuple[float, ...], ...], float]:
    """Materialized end-inclusive forward rows and terminal log mass."""
    graph = lattice.graph
    n = lattice.frames
    if n == 0:
        return (), ZERO
    initial = [0.0 if state in graph.starts else ZERO for state in range(lattice.states)]
    rows: list[tuple[float, ...]] = []
    previous = tuple(initial)
    for frame in range(n):
        weights = lattice.weights[frame]
        if frame == 0:
            row = tuple(weights[state] + previous[state] if weights[state] != ZERO else ZERO
                        for state in range(lattice.states))
        else:
            row = tuple(
                weights[state] + logsumexp(previous[origin] for origin in graph.predecessors[state])
                if weights[state] != ZERO
                else ZERO
                for state in range(lattice.states)
            )
        rows.append(row)
        previous = row
    log_mass = logsumexp(rows[-1][state] for state in graph.ends)
    if log_mass == ZERO:
        raise NoAlignment("forward pass found no legal terminal state")
    return tuple(rows), log_mass


def backward_table(lattice: Lattice) -> tuple[tuple[float, ...], ...]:
    """End-exclusive suffix rows: ``B[f][s]`` excludes frame ``f`` emission."""
    graph = lattice.graph
    n = lattice.frames
    if n == 0:
        return ()
    rows: list[tuple[float, ...]] = [
        tuple(0.0 if state in graph.ends else ZERO for state in range(lattice.states))
    ]
    for frame in range(n - 2, -1, -1):
        next_row = rows[-1]
        current = tuple(
            logsumexp(lattice.weights[frame + 1][destination] + next_row[destination]
                      for destination in graph.successors[state])
            for state in range(lattice.states)
        )
        rows.append(current)
    return tuple(reversed(rows))
