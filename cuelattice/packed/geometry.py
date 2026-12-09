"""Compile exactly the frame states that belong to complete CTC paths."""
from dataclasses import dataclass

from ..errors import BudgetExceeded, InputError, NoAlignment
from ..graph import Graph, build_graph
from ..reachability import allowed, min_frames
from ..utterance import Utterance
from ..windows import index_windows

DEFAULT_PROBE_LIMIT = 1_000_000


@dataclass(frozen=True, slots=True)
class Geometry:
    graph: Graph
    rows: tuple[tuple[int, ...], ...]
    active_cells: int
    probes: int


def compile_geometry(sample: Utterance, probe_limit: int) -> Geometry:
    if type(probe_limit) is not int or probe_limit < 1:
        raise InputError("probe limit must be a positive integer")
    frames = len(sample.scores)
    if frames < min_frames(sample.target):
        raise NoAlignment("insufficient frames for the target and required blank separators")
    graph = build_graph(sample.target, sample.vocabulary.blank)
    if not frames:
        return Geometry(graph, (), 0, 0)

    windows = index_windows(sample.windows, len(sample.target), frames)
    probes = 0

    def account(candidates: set[int]) -> None:
        nonlocal probes
        probes += len(candidates)
        if probes > probe_limit:
            raise BudgetExceeded(f"{sample.key}: reachability exceeded {probe_limit} state probes")

    suffix = []
    candidates = set(graph.ends)
    for frame in range(frames - 1, -1, -1):
        account(candidates)
        active = {state for state in candidates if allowed(state, frame, windows)}
        if not active:
            raise NoAlignment("the target windows admit no complete CTC path")
        suffix.append(active)
        if frame:
            candidates = {origin for state in active for origin in graph.predecessors[state]}

    rows = []
    candidates = set(graph.starts)
    while suffix:
        account(candidates)
        active = candidates.intersection(suffix.pop())
        if not active:
            raise NoAlignment("the target windows admit no complete CTC path")
        rows.append(tuple(sorted(active)))
        if suffix:
            candidates = {end for state in active for end in graph.successors[state]}
    return Geometry(graph, tuple(rows), sum(map(len, rows)), probes)
