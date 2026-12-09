"""Maximum-weight path and deterministic predecessor ties."""
from .logarithms import ZERO
from .problem import Problem


def best_path(problem: Problem) -> tuple[float, tuple[int, ...]]:
    if not problem.frames:
        return 0.0, ()
    graph = problem.graph
    previous = tuple(problem.weight(0, state) if state in graph.starts else ZERO
                     for state in range(len(graph.classes)))
    pointers: list[tuple[int, ...]] = []
    for frame in range(1, problem.frames):
        origins = tuple(max(edges, key=previous.__getitem__) for edges in graph.predecessors)
        previous = tuple(previous[origin] + problem.weight(frame, state)
                         for state, origin in enumerate(origins))
        pointers.append(origins)
    terminal = max(graph.ends, key=previous.__getitem__)
    weight = previous[terminal]
    path = [terminal]
    for row in reversed(pointers):
        path.append(row[path[-1]])
    return weight, tuple(reversed(path))
