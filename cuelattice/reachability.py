"""Early structural rejection independent of emission probabilities."""
from itertools import pairwise

from .errors import NoAlignment
from .graph import Graph
from .windows import Window


def min_frames(target: tuple[int, ...]) -> int:
    return len(target) + sum(left == right for left, right in pairwise(target))


def allowed(state: int, frame: int, windows: dict[int, Window]) -> bool:
    if state % 2 == 0:
        return True
    window = windows.get(state // 2)
    return window is None or window.start <= frame < window.stop


def verify_feasible(graph: Graph, frames: int, windows: dict[int, Window]) -> None:
    if not windows:
        return
    active = set(graph.starts)
    for frame in range(frames):
        if frame:
            active = {end for state in active for end in graph.successors[state]}
        active = {state for state in active if allowed(state, frame, windows)}
        if not active:
            break
    if active.isdisjoint(graph.ends):
        raise NoAlignment("the target windows admit no complete CTC path")
