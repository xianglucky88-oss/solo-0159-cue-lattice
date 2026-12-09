"""End-exclusive suffix weights, with zero-length suffix at terminal states."""
from .logarithms import ZERO, logsumexp
from .problem import Problem


def backward_rows(problem: Problem) -> tuple[tuple[float, ...], ...]:
    if not problem.frames:
        return ()
    graph = problem.graph
    rows = [tuple(0.0 if state in graph.ends else ZERO for state in range(len(graph.classes)))]
    for frame in range(problem.frames - 1, 0, -1):
        suffix = rows[-1]
        incoming = tuple(problem.weight(frame, state) + suffix[state] for state in range(len(suffix)))
        rows.append(tuple(logsumexp(incoming[state] for state in edges) for edges in graph.successors))
    return tuple(reversed(rows))
