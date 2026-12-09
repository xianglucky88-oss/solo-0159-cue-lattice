"""End-inclusive forward probabilities, iterable in increasing frame order."""
from collections.abc import Iterator

from .logarithms import ZERO, logsumexp
from .problem import Problem


def forward_rows(problem: Problem) -> Iterator[tuple[float, ...]]:
    graph = problem.graph
    previous = [0.0 if state in graph.starts else ZERO for state in range(len(graph.classes))]
    for frame in range(problem.frames):
        row = tuple(problem.weight(frame, state) + logsumexp(previous[index] for index in sources)
                    if frame else problem.weight(frame, state) + previous[state]
                    for state, sources in enumerate(graph.predecessors))
        yield row
        previous = row


def terminal_mass(problem: Problem, last: tuple[float, ...]) -> float:
    if not problem.frames:
        return 0.0
    return logsumexp(last[state] for state in problem.graph.ends)
